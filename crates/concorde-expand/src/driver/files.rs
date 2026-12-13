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
    /// The file a token comes from (tokens of synthesized text have none).
    pub fn file_of_tok(&self, tok: usize) -> Option<usize> {
        let lo = *self.toks.lo.get(tok)?;
        if lo >= EXT_BASE || self.files.is_empty() {
            return None;
        }
        Some(self.files.partition_point(|f| f.start <= lo).max(1) - 1)
    }

    /// `(file path, line, column)`, 1-based, of the first byte of token `tok`.
    pub fn locate(&self, tok: usize) -> Option<(PathBuf, u32, u32)> {
        let f = self.file_of_tok(tok)?;
        let (lo, start) = (self.toks.lo[tok] as usize, self.files[f].start as usize);
        let text = &self.src.base[start..lo];
        let line = 1 + text.iter().filter(|&&b| b == b'\n').count() as u32;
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
            self.lexer.get_or_insert_with(|| CpuLexer::new(4))
        }
    }

    /// Lexes `bytes` as a new file and appends its tokens (and the bytes) to the buffers. Returns the token range.
    pub fn add_source(&mut self, path: PathBuf, bytes: Vec<u8>) -> Result<(usize, usize), String> {
        let out = self.lexer_for(bytes.len()).lex_blocking(&bytes, &[0, bytes.len() as u32])?;
        let base = self.src.base.len() as u32;
        // Local symbol ids (>= the pre-seeded ones) are mapped to global ones by text.
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in concorde_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            let text = &bytes[out.sym_lo()[id] as usize..out.sym_hi()[id] as usize];
            map[id] = self.syms.intern(&mut self.src, text);
        }
        self.src.base.extend_from_slice(&bytes);
        self.files.push(FileMeta { path, start: base });
        let first = self.toks.len();
        for i in 0..out.token_count() {
            let k = out.kind()[i];
            let mut aux = out.aux()[i];
            let has_sym = k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && aux != NO_SYM);
            if has_sym {
                aux = map[aux as usize];
            }
            self.toks.push(k, out.flags()[i], out.lo()[i] + base, out.hi()[i] + base, aux, 0);
        }
        Ok((first, self.toks.len()))
    }

    /// Lexes `bytes` as synthesized text (in the source extension) and appends its tokens. Returns the token range.
    pub fn add_synth_source(&mut self, bytes: &[u8]) -> Result<(usize, usize), String> {
        let text = std::str::from_utf8(bytes).map_err(|e| e.to_string())?;
        Ok(self.add_synth_batch(&[text], &[0])?[0])
    }

    /// Lexes several texts in one call and appends their tokens; token `i` of text `j` gets context `ctxs[j]`.
    /// Returns the token range of each text.
    pub fn add_synth_batch(&mut self, texts: &[&str], ctxs: &[u32]) -> Result<Vec<(usize, usize)>, String> {
        let total: usize = texts.iter().map(|t| t.len()).sum();
        let mut bytes = Vec::with_capacity(total);
        let mut fs = vec![0u32];
        for t in texts {
            bytes.extend_from_slice(t.as_bytes());
            fs.push(bytes.len() as u32);
        }
        let out = self.lexer_for(bytes.len()).lex_blocking(&bytes, &fs)?;
        let (base, _) = self.src.add(&bytes);
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in concorde_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            let text = &bytes[out.sym_lo()[id] as usize..out.sym_hi()[id] as usize];
            map[id] = self.syms.intern(&mut self.src, text);
        }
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

    /// Reads `rel` relative to the directory of the file containing `tok`.
    pub fn read_relative(&self, tok: usize, rel: &str) -> Result<(PathBuf, Vec<u8>), String> {
        let f = self.file_of_tok(tok).ok_or("the invocation is not in a source file")?;
        let dir = self.files[f].path.parent().ok_or("file without directory")?;
        let path = dir.join(rel);
        let bytes = std::fs::read(&path).map_err(|e| format!("couldn't read {}: {e}", path.display()))?;
        Ok((path, bytes))
    }

    /// First token of the outermost invocation that led to `node` (what `line!` and friends report), `fallback` if
    /// there is none.
    pub fn outer_tok(&self, node: u32, fallback: u32) -> u32 {
        if node == NONE {
            return fallback;
        }
        let a = &self.arena;
        let mut best = fallback;
        let mut n = node;
        loop {
            let p = a.parent[n as usize];
            if p == NONE {
                return best;
            }
            let under_macro = matches!(a.kind(p as usize), k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO);
            if (a.kind(n as usize) == k::FILE && a.kind(p as usize) != k::MOD) || under_macro {
                // `n` is the root of the expansion of `p`: continue from the call that produced it.
                if let Some(seg) = a.children(p as usize).find(|&c| a.kind(c) == k::PATH_SEG) {
                    best = a.tok_lo[seg];
                } else {
                    best = a.tok_lo[p as usize];
                }
            }
            n = p;
        }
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
