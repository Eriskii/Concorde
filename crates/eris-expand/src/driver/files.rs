//! Source files known to the expander: positions (`line!`, `file!`), `include!` and friends, and lexing a file that
//! was not part of the initial load.

use super::*;
use eris_lex::cpu::CpuLexer;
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

    /// Lexes `bytes` as a new file and appends its tokens (and the bytes) to the buffers. Returns the token range.
    pub fn add_source(&mut self, path: PathBuf, bytes: Vec<u8>) -> Result<(usize, usize), String> {
        let lexer = self.lexer.get_or_insert_with(|| CpuLexer::new(1));
        let out = lexer.lex_blocking(&bytes, &[0, bytes.len() as u32])?;
        let base = self.src.base.len() as u32;
        // Local symbol ids (>= the pre-seeded ones) are mapped to global ones by text.
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in eris_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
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
        let lexer = self.lexer.get_or_insert_with(|| CpuLexer::new(1));
        let out = lexer.lex_blocking(bytes, &[0, bytes.len() as u32])?;
        let (base, _) = self.src.add(bytes);
        let mut map: Vec<u32> = (0..out.symbol_count() as u32).collect();
        for id in eris_lex::sym::FIRST_DYNAMIC as usize..out.symbol_count() {
            let text = &bytes[out.sym_lo()[id] as usize..out.sym_hi()[id] as usize];
            map[id] = self.syms.intern(&mut self.src, text);
        }
        let first = self.toks.len();
        for i in 0..out.token_count() {
            let k = out.kind()[i];
            let mut aux = out.aux()[i];
            if k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && aux != NO_SYM) {
                aux = map[aux as usize];
            }
            self.toks.push(k, out.flags()[i], out.lo()[i] + base, out.hi()[i] + base, aux, 0);
        }
        Ok((first, self.toks.len()))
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
            if a.kind(n as usize) == k::FILE && a.kind(p as usize) != k::MOD {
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

    /// A path as `file!` shows it: relative to the library root when under it.
    pub fn display_path(&self, p: &std::path::Path) -> String {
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
