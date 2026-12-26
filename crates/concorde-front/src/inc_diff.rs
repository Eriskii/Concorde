//! Sub-millisecond item-signature & function-body diffing for incremental builds (`IncDiff`).
//!
//! Lexes and header-parses ONLY modified `.rs` file(s) on the calling thread via `concorde-lex`'s single-file
//! [`Worker`](concorde_lex::cpu::stream::Worker) and `concorde-syntax`'s zero-`PageBuf` [`FileParser`], computing:
//! - A file-level `file_sig_hash` covering every non-body token (item headers, types, fields, traits, impls,
//!   generics, `where`, attributes, `use`, `mod`, `macro_rules!`, `const`, `static`), invariant to line/byte shifts
//!   inside function bodies and invariant to whitespace / non-doc comments.
//! - Per-item `(item_path, sig_hash, body_hash, body_span)` fingerprints for every item in the file.
//! - Sound incremental classification [`classify_edit`] returning [`IncEdit::NoOp`], [`IncEdit::BodyOnly`],
//!   [`IncEdit::CrateFrontier`], or [`IncEdit::Full`].
//! - Single-body [`reparse_body_tokens`] helper to deep-parse just a modified `fn` body `{ ... }` into an [`Arena`].

use concorde_cpu::{FxMap, FxSet};
use concorde_expand::arena::Arena;
use concorde_expand::tok::{Toks, kind as tk};
use concorde_lex::cpu::stream::{LOCAL_TAG, SYM_NONE, TokenOut, Worker, lex_file_into};
use concorde_syntax::ast;
use concorde_syntax::cpu::{CpuParser, FileArena, FileParser, FileTokens};
use concorde_syntax::isa::ENTRY_BODY_BASE;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Magic header for serialized [`FileFingerprint`] tables (`CCFP\x00\x01`).
pub const FINGERPRINT_MAGIC: [u8; 6] = *b"CCFP\x00\x01";
pub const FINGERPRINT_SCHEMA: u32 = 1;

/// Per-item fingerprint extracted from one source file's header AST.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemFingerprint {
    /// Hierarchical path within the file/module (e.g. `"foo"`, `"sub::bar"`, `"impl#0(Foo)::baz"`).
    pub item_path: String,
    /// `concorde_syntax::ast::*` node kind (`FN`, `STRUCT`, `IMPL`, `TRAIT`, `CONST`, `STATIC`, `MOD`, ...).
    pub kind: u16,
    /// Hash of all signature/non-body tokens of this item (also includes body tokens for `const fn`, `async fn`,
    /// `gen fn`, RPIT `-> impl Trait`, or bodies containing macros/exported items).
    pub sig_hash: u64,
    /// Hash of the function body tokens `{ ... }` for body-only-patchable `FN` items; `None` otherwise.
    pub body_hash: Option<u64>,
    /// Byte span `(lo, hi)` of the `FN_BODY` (`{ ... }`) inside the source file, if `body_hash.is_some()`.
    pub body_span: Option<(u32, u32)>,
    /// Whether this `FN` (or an enclosing `impl`/`trait`) declares generic parameters.
    pub is_generic: bool,
    /// Whether this `FN` carries `#[inline]` / `#[inline(always)]`.
    pub is_inline_attr: bool,
    /// Whether this item has non-private visibility.
    pub is_pub: bool,
}

/// Complete incremental fingerprint of one `.rs` source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub crate_name: String,
    /// Module path prefix inside the crate (e.g. `""` for crate root, `"foo::bar"` for submodule).
    pub mod_path: String,
    /// Fast 64-bit hash of the raw file bytes.
    pub content_hash: u64,
    /// Hash of every non-body token in the file (body-shift and comment/whitespace invariant).
    pub file_sig_hash: u64,
    /// Whether the file contains `#[macro_export]` (a signature/macro edit here can affect downstream crates).
    pub has_macro_export: bool,
    /// Whether lexing or header parsing failed on this file.
    pub parse_error: bool,
    /// Deterministic per-item fingerprints in pre-order.
    pub items: Vec<ItemFingerprint>,
}

/// A modified (or deleted) source file passed to [`classify_edit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModifiedFile {
    pub path: PathBuf,
    pub crate_name: String,
    pub mod_path: String,
    /// `Some(bytes)` for current file contents, or `None` if the file was deleted.
    pub content: Option<Vec<u8>>,
}

impl ModifiedFile {
    /// Reads `path` from disk (`content: None` if the file no longer exists).
    pub fn from_disk(
        path: impl Into<PathBuf>,
        crate_name: impl Into<String>,
        mod_path: impl Into<String>,
    ) -> Result<Self, String> {
        let path = path.into();
        let content = match std::fs::read(&path) {
            Ok(b) => Some(b),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("read {}: {e}", path.display())),
        };
        Ok(Self { path, crate_name: crate_name.into(), mod_path: mod_path.into(), content })
    }
}

/// One function whose body changed while all signatures across the crate stayed identical.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedFnBody {
    pub crate_name: String,
    pub file: PathBuf,
    pub item_path: String,
    pub old_body_hash: u64,
    pub new_body_hash: u64,
    /// Byte span `(lo, hi)` of the updated `{ ... }` body in the modified file's bytes.
    pub body_span: (u32, u32),
    pub is_generic: bool,
    pub is_inline_attr: bool,
    pub is_pub: bool,
}

/// Incremental rebuild classification produced by [`classify_edit`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IncEdit {
    /// Zero semantic changes (e.g. untouched bytes, whitespace-only, or non-doc comment edits).
    NoOp,
    /// Only body-editable `fn` bodies changed; all crate signatures, types, layouts, and macros are identical.
    BodyOnly(Vec<ChangedFnBody>),
    /// Signatures, items, types, or non-exported macros changed in these crates (sorted, deduplicated); downstream
    /// dependents of these crates must rebuild from the crate frontier.
    CrateFrontier(Vec<String>),
    /// A `#[macro_export]` file changed, a parse/lex error occurred, or an unknown/structural change forces a full
    /// rebuild.
    Full,
}

/// Deep-parsed token stream and AST arena of a single reparsed function body (`reparse_body_tokens`).
#[derive(Clone)]
pub struct ReparsedBody {
    /// Original byte span `(lo, hi)` within the file passed to [`reparse_body_tokens`].
    pub span: (u32, u32),
    /// Raw bytes of the function body (`{ ... }`).
    pub src: Vec<u8>,
    /// Lexed tokens (offsets `lo`/`hi` are relative to `src`).
    pub toks: Toks,
    /// Symbol table offsets into `src` (`u32::MAX` for pre-seeded symbols that did not occur in `src`).
    pub sym_lo: Vec<u32>,
    pub sym_hi: Vec<u32>,
    /// Deep-parsed AST arena rooted at the `ENTRY_BODY_BASE` block/statements.
    pub arena: Arena,
}

impl ReparsedBody {
    /// Total number of local symbols (pre-seeded + dynamic) in `sym_lo`/`sym_hi`.
    #[inline]
    pub fn sym_count(&self) -> usize {
        self.sym_lo.len()
    }

    /// Raw bytes of local symbol `sym` (handles both pre-seeded keywords and dynamic identifiers).
    #[inline]
    pub fn sym_text(&self, sym: u32) -> &[u8] {
        let idx = sym as usize;
        if let (Some(&lo), Some(&hi)) = (self.sym_lo.get(idx), self.sym_hi.get(idx))
            && lo != u32::MAX
            && lo <= hi
            && (hi as usize) <= self.src.len()
        {
            return &self.src[lo as usize..hi as usize];
        }
        concorde_lex::sym::PRESEEDED.get(idx).map_or(&[][..], |s| s.as_bytes())
    }

    /// UTF-8 text of local symbol `sym` (`""` if not valid UTF-8).
    #[inline]
    pub fn sym_str(&self, sym: u32) -> &str {
        std::str::from_utf8(self.sym_text(sym)).unwrap_or("")
    }

    /// Raw bytes of token `tok` in `self.src`.
    #[inline]
    pub fn tok_text(&self, tok: u32) -> &[u8] {
        let i = tok as usize;
        match (self.toks.lo.get(i), self.toks.hi.get(i)) {
            (Some(&lo), Some(&hi)) if lo <= hi && (hi as usize) <= self.src.len() => &self.src[lo as usize..hi as usize],
            _ => &[],
        }
    }

    /// Body-relative byte span `[lo, hi]` of AST node `node` (`[u32::MAX, u32::MAX]` if empty/out of range).
    #[inline]
    pub fn node_span(&self, node: usize) -> [u32; 2] {
        let (lo, hi) = (self.arena.tok_lo[node] as usize, self.arena.tok_hi[node] as usize);
        match (self.toks.lo.get(lo), hi.checked_sub(1).and_then(|h| self.toks.hi.get(h))) {
            (Some(&l), Some(&h)) => [l, h],
            _ => [u32::MAX, u32::MAX],
        }
    }

    /// File-relative byte span `[lo, hi]` of AST node `node` (shifted by `self.span.0`).
    #[inline]
    pub fn node_file_span(&self, node: usize) -> [u32; 2] {
        let [l, h] = self.node_span(node);
        if l == u32::MAX { [u32::MAX, u32::MAX] } else { [l.saturating_add(self.span.0), h.saturating_add(self.span.0)] }
    }

    /// Indices of top-level root nodes in `self.arena` (`parent == u32::MAX`).
    pub fn root_nodes(&self) -> Vec<usize> {
        self.arena
            .parent
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (p == concorde_expand::arena::NONE).then_some(i))
            .collect()
    }

    /// Whether the reparsed body contains any macro invocation or macro definition node (`E_MACRO`, `STMT_MACRO`,
    /// `TY_MACRO`, `PAT_MACRO`, `MACRO_CALL`, `MACRO_RULES`, `MACRO2`), which requires macro expansion rather than
    /// direct AST flattening.
    pub fn has_macros(&self) -> bool {
        (0..self.arena.len()).any(|i| {
            matches!(
                self.arena.kind(i),
                ast::E_MACRO
                    | ast::STMT_MACRO
                    | ast::TY_MACRO
                    | ast::PAT_MACRO
                    | ast::MACRO_CALL
                    | ast::MACRO_RULES
                    | ast::MACRO2
            )
        })
    }

    /// Remaps all local symbol IDs in `self.toks.aux` and `self.arena.payload` through `map_sym(text)` (leaving
    /// unmapped symbols untouched when `map_sym` returns `None`). Returns the `local_id -> mapped_id` table.
    pub fn remap_symbols(&mut self, mut map_sym: impl FnMut(&[u8]) -> Option<u32>) -> Vec<u32> {
        let n_syms = self.sym_count();
        let mut table = Vec::with_capacity(n_syms);
        for id in 0..n_syms as u32 {
            let mapped = map_sym(self.sym_text(id)).unwrap_or(id);
            table.push(mapped);
        }
        for i in 0..self.toks.len() {
            let a = self.toks.aux[i];
            if Toks::is_sym(self.toks.kind[i], a)
                && let Some(&m) = table.get(a as usize)
            {
                self.toks.aux[i] = m;
            }
        }
        let ptable = concorde_load::payload::table();
        for i in 0..self.arena.len() {
            let pl = self.arena.payload[i];
            if pl != u32::MAX
                && concorde_load::payload::class_of(&ptable, self.arena.head[i]) == 1
                && let Some(&m) = table.get(pl as usize)
            {
                self.arena.payload[i] = m;
            }
        }
        table
    }

    /// Converts this reparsed body directly into a `concorde_expand::driver::LazyBody` for `Flattener` reuse.
    pub fn into_lazy_body(self) -> concorde_expand::driver::LazyBody {
        concorde_expand::driver::LazyBody { arena: self.arena, toks: Some(self.toks), src: Some(self.src) }
    }
}

/// Fast deterministic 64-bit content hash (8-byte Wyhash/Fx mixer).
#[inline]
pub fn content_hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut chunks = bytes.chunks_exact(8);
    for c in chunks.by_ref() {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h.rotate_left(7) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut w = [0u8; 8];
        w[..rem.len()].copy_from_slice(rem);
        h = (h.rotate_left(7) ^ u64::from_le_bytes(w)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[inline]
fn mix_u64(h: &mut u64, v: u64) {
    *h = (h.rotate_left(7) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
}

#[inline]
fn mix_bytes(h: &mut u64, b: &[u8]) {
    mix_u64(h, b.len() as u64);
    mix_u64(h, content_hash(b));
}

#[inline]
fn finish_hash(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Shared process-wide `CpuParser` singleton (grammar built once per process, <1 ms).
fn shared_parser() -> Result<&'static CpuParser<'static>, String> {
    static PARSER: OnceLock<Result<CpuParser<'static>, String>> = OnceLock::new();
    PARSER
        .get_or_init(|| {
            let prog: &'static concorde_syntax::program::Program =
                Box::leak(Box::new(concorde_syntax::grammar::build()?));
            CpuParser::new(prog)
        })
        .as_ref()
        .map_err(Clone::clone)
}

struct Scratch {
    worker: Worker,
    fp: FileParser,
    kind: Vec<u8>,
    flags: Vec<u8>,
    lo: Vec<u32>,
    hi: Vec<u32>,
    aux: Vec<u32>,
    class: Vec<u8>,
    tm: Vec<u32>,
    head: Vec<u32>,
    parent: Vec<u32>,
    size: Vec<u32>,
    tok_lo: Vec<u32>,
    tok_hi: Vec<u32>,
    payload: Vec<u32>,
}

impl Scratch {
    fn new() -> Result<Self, String> {
        Ok(Self {
            worker: Worker::new(),
            fp: FileParser::new()?,
            kind: Vec::new(),
            flags: Vec::new(),
            lo: Vec::new(),
            hi: Vec::new(),
            aux: Vec::new(),
            class: Vec::new(),
            tm: Vec::new(),
            head: Vec::new(),
            parent: Vec::new(),
            size: Vec::new(),
            tok_lo: Vec::new(),
            tok_hi: Vec::new(),
            payload: Vec::new(),
        })
    }

    fn lex(&mut self, src: &[u8]) -> usize {
        let cap = src.len() + 1;
        if self.kind.len() < cap {
            self.kind.resize(cap, 0);
            self.flags.resize(cap, 0);
            self.lo.resize(cap, 0);
            self.hi.resize(cap, 0);
            self.aux.resize(cap, 0);
        }
        if src.len() < 4096 {
            self.worker.tab.init_small();
        } else {
            self.worker.tab.init();
        }
        let mut out = TokenOut {
            kind: self.kind.as_mut_ptr(),
            flags: self.flags.as_mut_ptr(),
            lo: self.lo.as_mut_ptr(),
            hi: self.hi.as_mut_ptr(),
            aux: self.aux.as_mut_ptr(),
            n: 0,
        };
        let n = lex_file_into(&mut self.worker, src, 0, src.len(), &mut out);
        // Strip `LOCAL_TAG` from symbol-bearing tokens so `aux` directly indexes `worker.tab.keys`.
        for i in 0..n {
            if Toks::is_sym(self.kind[i], self.aux[i]) {
                self.aux[i] &= !LOCAL_TAG;
            }
        }
        n
    }

    fn sym_text<'a>(&self, src: &'a [u8], id: u32) -> &'a [u8] {
        let idx = (id & !LOCAL_TAG) as usize;
        if let Some(k) = self.worker.tab.keys.get(idx) {
            if k.lo != SYM_NONE {
                let lo = k.lo as usize;
                let hi = (lo + k.len as usize).min(src.len());
                return &src[lo..hi];
            }
        }
        concorde_lex::sym::PRESEEDED.get(idx).map_or(&[][..], |s| s.as_bytes())
    }
}

thread_local! {
    static SCRATCH: RefCell<Option<Scratch>> = const { RefCell::new(None) };
}

fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> Result<R, String>) -> Result<R, String> {
    SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(Scratch::new()?);
        }
        f(guard.as_mut().unwrap())
    })
}

/// Lexes and header-parses a single `.rs` source buffer in-process (`< 0.5 ms` typical), computing its
/// [`FileFingerprint`].
pub fn fingerprint_file(
    path: impl Into<PathBuf>,
    crate_name: impl Into<String>,
    mod_path: impl Into<String>,
    src: &[u8],
) -> Result<FileFingerprint, String> {
    let path = path.into();
    let crate_name = crate_name.into();
    let mod_path = mod_path.into();
    let ch = content_hash(src);
    let parser = shared_parser()?;

    with_scratch(|sc| {
        let n = sc.lex(src);
        let has_lex_err = sc.kind[..n].contains(&tk::ERROR);
        if sc.class.len() < n {
            sc.class.resize(n, 0);
            sc.tm.resize(n, 0);
        }
        let ft = FileTokens {
            kind: &sc.kind[..n],
            flags: &sc.flags[..n],
            lo: &sc.lo[..n],
            aux: &sc.aux[..n],
        };
        let trees = sc.fp.trees(&ft, &mut sc.class[..n], &mut sc.tm[..n]);
        if has_lex_err || !trees.perfect {
            return Ok(FileFingerprint {
                path,
                crate_name,
                mod_path,
                content_hash: ch,
                file_sig_hash: ch,
                has_macro_export: true,
                parse_error: true,
                items: Vec::new(),
            });
        }
        let parsed = sc.fp.parse(parser, &ft, &sc.class[..n], &sc.tm[..n], &trees)?;
        if parsed.error.is_some() {
            return Ok(FileFingerprint {
                path,
                crate_name,
                mod_path,
                content_hash: ch,
                file_sig_hash: ch,
                has_macro_export: true,
                parse_error: true,
                items: Vec::new(),
            });
        }
        let nn = parsed.n_nodes;
        if sc.head.len() < nn {
            sc.head.resize(nn, 0);
            sc.parent.resize(nn, 0);
            sc.size.resize(nn, 0);
            sc.tok_lo.resize(nn, 0);
            sc.tok_hi.resize(nn, 0);
            sc.payload.resize(nn, 0);
        }
        if nn > 0 {
            let mut out = FileArena {
                head: &mut sc.head[..nn],
                parent: &mut sc.parent[..nn],
                size: &mut sc.size[..nn],
                tok_lo: &mut sc.tok_lo[..nn],
                tok_hi: &mut sc.tok_hi[..nn],
                payload: &mut sc.payload[..nn],
            };
            sc.fp.write_arena(&mut out);
        }

        // Identify all body-only-editable `FN_BODY` token ranges and collect per-item fingerprints.
        let mut editable_bodies: Vec<(u32, u32)> = Vec::new();
        let mut has_macro_export = false;
        let mut items = Vec::new();
        if nn > 0 {
            let mut ctx = WalkCtx {
                sc,
                src,
                n_toks: n,
                n_nodes: nn,
                editable_bodies: &mut editable_bodies,
                has_macro_export: &mut has_macro_export,
                items: &mut items,
                impl_ord: FxMap::default(),
            };
            ctx.walk_container(0, &mod_path, false);
        }

        // Compute `file_sig_hash`: hash every token in `0..n` EXCEPT editable `FN_BODY` interiors (replaced with a
        // fixed sentinel so edits inside editable function bodies never disturb `file_sig_hash`).
        editable_bodies.sort_unstable_by_key(|&(lo, _)| lo);
        let file_sig_hash = hash_tokens_skipping(sc, src, 0, n, &editable_bodies);

        Ok(FileFingerprint {
            path,
            crate_name,
            mod_path,
            content_hash: ch,
            file_sig_hash,
            has_macro_export,
            parse_error: false,
            items,
        })
    })
}

/// Fingerprints a batch of `(path, crate_name, mod_path, bytes)` files (in parallel on `shared_pool()` for `>= 4`
/// files).
pub fn fingerprint_files(files: &[(PathBuf, String, String, Vec<u8>)]) -> Result<Vec<FileFingerprint>, String> {
    if files.len() < 4 {
        return files.iter().map(|(p, c, m, b)| fingerprint_file(p.clone(), c.clone(), m.clone(), b)).collect();
    }
    let _ = shared_parser()?;
    let pool = concorde_cpu::shared_pool();
    let results: Vec<std::sync::Mutex<Option<Result<FileFingerprint, String>>>> =
        (0..files.len()).map(|_| std::sync::Mutex::new(None)).collect();
    pool.for_each_claimed(files.len(), 1, |i| {
        let (p, c, m, b) = &files[i];
        let r = fingerprint_file(p.clone(), c.clone(), m.clone(), b);
        *results[i].lock().unwrap() = Some(r);
    });
    results.into_iter().map(|m| m.into_inner().unwrap().expect("fingerprinted slot")).collect()
}

/// Classifies a set of modified files against previous fingerprints in sub-millisecond time.
pub fn classify_edit(prev_fingerprints: &[FileFingerprint], modified_files: &[ModifiedFile]) -> IncEdit {
    if modified_files.is_empty() {
        return IncEdit::NoOp;
    }
    let prev_by_path: FxMap<&Path, &FileFingerprint> =
        prev_fingerprints.iter().map(|fp| (fp.path.as_path(), fp)).collect();

    let mut changed_bodies: Vec<ChangedFnBody> = Vec::new();
    let mut dirty_crates: FxSet<String> = FxSet::default();
    let mut need_full = false;

    for mf in modified_files {
        let Some(prev) = prev_by_path.get(mf.path.as_path()).copied() else {
            // New file added: affects its crate (or full if crate name is empty).
            if mf.crate_name.is_empty() {
                return IncEdit::Full;
            }
            dirty_crates.insert(mf.crate_name.clone());
            continue;
        };
        let Some(bytes) = &mf.content else {
            // File deleted.
            if prev.has_macro_export {
                return IncEdit::Full;
            }
            dirty_crates.insert(prev.crate_name.clone());
            continue;
        };
        // Fast path: raw bytes identical -> zero work!
        if content_hash(bytes) == prev.content_hash {
            continue;
        }
        let Ok(cur) = fingerprint_file(mf.path.clone(), mf.crate_name.clone(), mf.mod_path.clone(), bytes) else {
            return IncEdit::Full;
        };
        if cur.parse_error || prev.parse_error {
            need_full = true;
            continue;
        }
        // Check if file-level signatures or item signatures changed.
        if cur.file_sig_hash != prev.file_sig_hash
            || cur.has_macro_export != prev.has_macro_export
            || cur.items.len() != prev.items.len()
        {
            if prev.has_macro_export || cur.has_macro_export {
                need_full = true;
            } else {
                dirty_crates.insert(cur.crate_name.clone());
            }
            continue;
        }
        let mut sig_mismatch = false;
        let mut file_bodies = Vec::new();
        for (old_it, new_it) in prev.items.iter().zip(&cur.items) {
            if old_it.item_path != new_it.item_path
                || old_it.kind != new_it.kind
                || old_it.sig_hash != new_it.sig_hash
                || old_it.body_hash.is_some() != new_it.body_hash.is_some()
                || old_it.is_generic != new_it.is_generic
                || old_it.is_inline_attr != new_it.is_inline_attr
                || old_it.is_pub != new_it.is_pub
            {
                sig_mismatch = true;
                break;
            }
            if let (Some(ob), Some(nb), Some(span)) = (old_it.body_hash, new_it.body_hash, new_it.body_span)
                && ob != nb
            {
                file_bodies.push(ChangedFnBody {
                    crate_name: cur.crate_name.clone(),
                    file: cur.path.clone(),
                    item_path: new_it.item_path.clone(),
                    old_body_hash: ob,
                    new_body_hash: nb,
                    body_span: span,
                    is_generic: new_it.is_generic,
                    is_inline_attr: new_it.is_inline_attr,
                    is_pub: new_it.is_pub,
                });
            }
        }
        if sig_mismatch {
            if prev.has_macro_export || cur.has_macro_export {
                need_full = true;
            } else {
                dirty_crates.insert(cur.crate_name.clone());
            }
        } else {
            changed_bodies.extend(file_bodies);
        }
    }

    if need_full {
        return IncEdit::Full;
    }
    if !dirty_crates.is_empty() {
        let mut crates: Vec<String> = dirty_crates.into_iter().collect();
        crates.sort_unstable();
        return IncEdit::CrateFrontier(crates);
    }
    if changed_bodies.is_empty() {
        IncEdit::NoOp
    } else {
        IncEdit::BodyOnly(changed_bodies)
    }
}

/// Lexes and deep-parses ONLY the function body `{ ... }` at byte `span = (lo, hi)` within `src_bytes` so
/// incremental typecheck / borrowck / lowering can rebuild just that body in microseconds.
pub fn reparse_body_tokens(src_bytes: &[u8], span: (u32, u32)) -> Result<ReparsedBody, String> {
    let (lo, hi) = (span.0 as usize, span.1 as usize);
    if lo > hi || hi > src_bytes.len() {
        return Err(format!("reparse_body_tokens: invalid span ({lo}, {hi}) for {} bytes", src_bytes.len()));
    }
    let body_src = &src_bytes[lo..hi];
    let parser = shared_parser()?;
    with_scratch(|sc| {
        let n = sc.lex(body_src);
        if sc.kind[..n].contains(&tk::ERROR) {
            return Err("reparse_body_tokens: lexer error in function body".into());
        }
        let n_nodes = sc
            .fp
            .parse_pieces(parser, &sc.kind[..n], &sc.flags[..n], &sc.aux[..n], &[0], &[ENTRY_BODY_BASE], true)?
            .ok_or_else(|| "reparse_body_tokens: syntax error in function body".to_string())?;
        let mut arena = Arena {
            head: vec![0; n_nodes],
            parent: vec![0; n_nodes],
            size: vec![0; n_nodes],
            tok_lo: vec![0; n_nodes],
            tok_hi: vec![0; n_nodes],
            payload: vec![0; n_nodes],
        };
        if n_nodes > 0 {
            let mut out = FileArena {
                head: &mut arena.head,
                parent: &mut arena.parent,
                size: &mut arena.size,
                tok_lo: &mut arena.tok_lo,
                tok_hi: &mut arena.tok_hi,
                payload: &mut arena.payload,
            };
            sc.fp.write_arena(&mut out);
        }
        let toks = Toks {
            kind: sc.kind[..n].to_vec(),
            flags: sc.flags[..n].to_vec(),
            lo: sc.lo[..n].to_vec().into(),
            hi: sc.hi[..n].to_vec().into(),
            aux: sc.aux[..n].to_vec(),
            ctx: vec![0; n],
        };
        let n_syms = sc.worker.tab.keys.len();
        let mut sym_lo = Vec::with_capacity(n_syms);
        let mut sym_hi = Vec::with_capacity(n_syms);
        for k in &sc.worker.tab.keys {
            if k.lo == SYM_NONE {
                sym_lo.push(u32::MAX);
                sym_hi.push(u32::MAX);
            } else {
                sym_lo.push(k.lo);
                sym_hi.push(k.lo + k.len);
            }
        }
        Ok(ReparsedBody { span, src: body_src.to_vec(), toks, sym_lo, sym_hi, arena })
    })
}

// ── AST walking & token hashing ───────────────────────────────────────────────────────────────────────────

struct WalkCtx<'a> {
    sc: &'a Scratch,
    src: &'a [u8],
    n_toks: usize,
    n_nodes: usize,
    editable_bodies: &'a mut Vec<(u32, u32)>,
    has_macro_export: &'a mut bool,
    items: &'a mut Vec<ItemFingerprint>,
    impl_ord: FxMap<String, u32>,
}

impl<'a> WalkCtx<'a> {
    #[inline]
    fn kind(&self, n: usize) -> u16 {
        (self.sc.head[n] & 0xFFFF) as u16
    }

    #[inline]
    fn flags(&self, n: usize) -> u32 {
        self.sc.head[n] >> 16
    }

    #[inline]
    fn end(&self, n: usize) -> usize {
        (n + self.sc.size[n] as usize).min(self.n_nodes)
    }

    fn children(&self, n: usize) -> Vec<usize> {
        let end = self.end(n);
        let mut out = Vec::new();
        let mut c = n + 1;
        while c < end {
            out.push(c);
            c += (self.sc.size[c] as usize).max(1);
        }
        out
    }

    fn name_str(&self, n: usize) -> String {
        let pl = self.sc.payload[n];
        if pl == u32::MAX {
            return String::new();
        }
        String::from_utf8_lossy(self.sc.sym_text(self.src, pl)).into_owned()
    }

    fn qual_path(prefix: &str, seg: &str) -> String {
        if prefix.is_empty() {
            seg.to_owned()
        } else if seg.is_empty() {
            prefix.to_owned()
        } else {
            format!("{prefix}::{seg}")
        }
    }

    fn walk_container(&mut self, container: usize, prefix: &str, enclosing_generic: bool) {
        let kids = self.children(container);
        for c in kids {
            let kd = self.kind(c);
            match kd {
                ast::ATTR => {
                    if self.attr_is_named(c, b"macro_export") {
                        *self.has_macro_export = true;
                    }
                }
                ast::ITEM_LIST => self.walk_container(c, prefix, enclosing_generic),
                ast::FN => self.visit_fn(c, prefix, enclosing_generic),
                ast::MOD => {
                    let name = self.name_str(c);
                    let path = Self::qual_path(prefix, &name);
                    self.check_item_attrs(c);
                    let item_slot = self.items.len();
                    self.items.push(ItemFingerprint {
                        item_path: path.clone(),
                        kind: kd,
                        sig_hash: 0,
                        body_hash: None,
                        body_span: None,
                        is_generic: enclosing_generic,
                        is_inline_attr: false,
                        is_pub: (self.flags(c) & ast::VIS_MASK) != ast::VIS_PRIV,
                    });
                    let body_mark = self.editable_bodies.len();
                    if self.flags(c) & ast::F_INLINE != 0 {
                        self.walk_container(c, &path, enclosing_generic);
                    }
                    let tlo = self.sc.tok_lo[c] as usize;
                    let thi = (self.sc.tok_hi[c] as usize).min(self.n_toks);
                    let mut sub_bodies = self.editable_bodies[body_mark..].to_vec();
                    sub_bodies.sort_unstable_by_key(|&(lo, _)| lo);
                    self.items[item_slot].sig_hash =
                        hash_tokens_skipping(self.sc, self.src, tlo, thi, &sub_bodies);
                }
                ast::IMPL => {
                    let has_gen = enclosing_generic || self.has_generics_child(c);
                    let label = self.impl_label(c, prefix);
                    let ord = self.impl_ord.entry(label.clone()).or_insert(0);
                    let path = format!("{label}#{ord}");
                    *ord += 1;
                    self.check_item_attrs(c);
                    let item_slot = self.items.len();
                    self.items.push(ItemFingerprint {
                        item_path: path.clone(),
                        kind: kd,
                        sig_hash: 0,
                        body_hash: None,
                        body_span: None,
                        is_generic: has_gen,
                        is_inline_attr: false,
                        is_pub: false,
                    });
                    let body_mark = self.editable_bodies.len();
                    self.walk_container(c, &path, has_gen);
                    let tlo = self.sc.tok_lo[c] as usize;
                    let thi = (self.sc.tok_hi[c] as usize).min(self.n_toks);
                    let mut sub_bodies = self.editable_bodies[body_mark..].to_vec();
                    sub_bodies.sort_unstable_by_key(|&(lo, _)| lo);
                    self.items[item_slot].sig_hash =
                        hash_tokens_skipping(self.sc, self.src, tlo, thi, &sub_bodies);
                }
                ast::TRAIT => {
                    let has_gen = enclosing_generic || self.has_generics_child(c);
                    let name = self.name_str(c);
                    let path = Self::qual_path(prefix, &name);
                    self.check_item_attrs(c);
                    let item_slot = self.items.len();
                    self.items.push(ItemFingerprint {
                        item_path: path.clone(),
                        kind: kd,
                        sig_hash: 0,
                        body_hash: None,
                        body_span: None,
                        is_generic: has_gen,
                        is_inline_attr: false,
                        is_pub: (self.flags(c) & ast::VIS_MASK) != ast::VIS_PRIV,
                    });
                    let body_mark = self.editable_bodies.len();
                    self.walk_container(c, &path, has_gen);
                    let tlo = self.sc.tok_lo[c] as usize;
                    let thi = (self.sc.tok_hi[c] as usize).min(self.n_toks);
                    let mut sub_bodies = self.editable_bodies[body_mark..].to_vec();
                    sub_bodies.sort_unstable_by_key(|&(lo, _)| lo);
                    self.items[item_slot].sig_hash =
                        hash_tokens_skipping(self.sc, self.src, tlo, thi, &sub_bodies);
                }
                ast::STRUCT
                | ast::ENUM
                | ast::UNION
                | ast::TYPE_ALIAS
                | ast::CONST
                | ast::STATIC
                | ast::MACRO_RULES
                | ast::MACRO2
                | ast::EXTERN_CRATE
                | ast::USE
                | ast::EXTERN_BLOCK
                | ast::MACRO_CALL
                | ast::REUSE => {
                    let name = self.name_str(c);
                    let seg = if name.is_empty() { format!("item_k{kd}") } else { name };
                    let path = Self::qual_path(prefix, &seg);
                    self.record_non_body_item(c, kd, &path, enclosing_generic);
                }
                _ => {}
            }
        }
    }

    fn visit_fn(&mut self, n: usize, prefix: &str, enclosing_generic: bool) {
        let flags = self.flags(n);
        let name = self.name_str(n);
        let path = Self::qual_path(prefix, &name);
        let is_pub = (flags & ast::VIS_MASK) != ast::VIS_PRIV;
        let is_generic = enclosing_generic || self.has_generics_child(n);
        let mut is_inline_attr = false;
        let mut has_body_affecting_attr = false;
        let mut fn_body: Option<usize> = None;

        for c in self.children(n) {
            let ck = self.kind(c);
            if ck == ast::ATTR {
                if self.attr_is_named(c, b"inline") {
                    is_inline_attr = true;
                }
                if self.attr_is_named(c, b"macro_export") {
                    *self.has_macro_export = true;
                }
                if self.attr_is_named(c, b"proc_macro")
                    || self.attr_is_named(c, b"proc_macro_derive")
                    || self.attr_is_named(c, b"proc_macro_attribute")
                {
                    has_body_affecting_attr = true;
                }
            } else if ck == ast::FN_BODY {
                fn_body = Some(c);
            }
        }

        // Soundness: `const fn`, `async fn`, `gen fn`, RPIT (`-> impl Trait`), proc-macro fns, or bodies
        // containing `macro_rules!`, `#[macro_export]`, `#[no_mangle]`, `#[export_name]`, `#[test]`, `#[bench]`,
        // `#[global_allocator]`, `#[panic_handler]`, `#[cfg`, `#[cfg_attr`, or `mod <name>;` MUST be hashed into
        // `sig_hash` so edits to them escalate to `CrateFrontier` / `Full` rather than `BodyOnly`!
        let has_rpit = self.subtree_contains_kind_outside_body(n, ast::TY_IMPL, fn_body);
        let sig_qual_blocks_body_only =
            (flags & (ast::F_CONST | ast::F_ASYNC | ast::F_GEN)) != 0 || has_rpit || has_body_affecting_attr;

        let tlo = self.sc.tok_lo[n] as usize;
        let thi = (self.sc.tok_hi[n] as usize).min(self.n_toks);

        if let Some(b) = fn_body {
            let blo = self.sc.tok_lo[b] as usize;
            let bhi = (self.sc.tok_hi[b] as usize).min(self.n_toks);
            let pure_body = !sig_qual_blocks_body_only && blo < bhi && self.body_is_pure_editable(blo, bhi);
            if pure_body {
                let skip = [(blo as u32, bhi as u32)];
                let sig_hash = hash_tokens_skipping(self.sc, self.src, tlo, thi, &skip);
                let body_hash = hash_tokens_skipping(self.sc, self.src, blo, bhi, &[]);
                let byte_lo = self.sc.lo[blo];
                let byte_hi = self.sc.hi[bhi - 1];
                self.editable_bodies.push((blo as u32, bhi as u32));
                self.items.push(ItemFingerprint {
                    item_path: path,
                    kind: ast::FN,
                    sig_hash,
                    body_hash: Some(body_hash),
                    body_span: Some((byte_lo, byte_hi)),
                    is_generic,
                    is_inline_attr,
                    is_pub,
                });
                return;
            }
        }

        // Body-less fn or signature-bearing fn body: hash the entire item into `sig_hash`.
        let sig_hash = hash_tokens_skipping(self.sc, self.src, tlo, thi, &[]);
        self.items.push(ItemFingerprint {
            item_path: path,
            kind: ast::FN,
            sig_hash,
            body_hash: None,
            body_span: None,
            is_generic,
            is_inline_attr,
            is_pub,
        });
    }

    fn record_non_body_item(&mut self, n: usize, kd: u16, path: &str, enclosing_generic: bool) {
        self.check_item_attrs(n);
        let tlo = self.sc.tok_lo[n] as usize;
        let thi = (self.sc.tok_hi[n] as usize).min(self.n_toks);
        let sig_hash = hash_tokens_skipping(self.sc, self.src, tlo, thi, &[]);
        let is_generic = enclosing_generic || self.has_generics_child(n);
        let is_pub = (self.flags(n) & ast::VIS_MASK) != ast::VIS_PRIV;
        self.items.push(ItemFingerprint {
            item_path: path.to_owned(),
            kind: kd,
            sig_hash,
            body_hash: None,
            body_span: None,
            is_generic,
            is_inline_attr: false,
            is_pub,
        });
    }

    fn check_item_attrs(&mut self, n: usize) {
        for c in self.children(n) {
            if self.kind(c) == ast::ATTR && self.attr_is_named(c, b"macro_export") {
                *self.has_macro_export = true;
            }
        }
    }

    fn attr_is_named(&self, attr: usize, want: &[u8]) -> bool {
        let pl = self.sc.payload[attr];
        pl != u32::MAX && self.sc.sym_text(self.src, pl) == want
    }

    fn has_generics_child(&self, n: usize) -> bool {
        self.children(n).into_iter().any(|c| self.kind(c) == ast::GENERICS)
    }

    fn subtree_contains_kind_outside_body(&self, n: usize, want: u16, body: Option<usize>) -> bool {
        let end = self.end(n);
        let (b_lo, b_hi) = body.map_or((end, end), |b| (b, self.end(b)));
        let mut i = n + 1;
        while i < end {
            if i == b_lo {
                i = b_hi;
                continue;
            }
            if self.kind(i) == want {
                return true;
            }
            i += 1;
        }
        false
    }

    fn impl_label(&self, imp: usize, prefix: &str) -> String {
        let mut ty_texts = Vec::new();
        for c in self.children(imp) {
            let ck = self.kind(c);
            if matches!(
                ck,
                ast::TY_PATH
                    | ast::TY_REF
                    | ast::TY_PTR
                    | ast::TY_SLICE
                    | ast::TY_ARRAY
                    | ast::TY_TUPLE
                    | ast::TY_DYN
                    | ast::TY_FN
                    | ast::TY_NEVER
            ) {
                let lo = self.sc.tok_lo[c] as usize;
                let hi = (self.sc.tok_hi[c] as usize).min(self.n_toks);
                if lo < hi {
                    let b_lo = self.sc.lo[lo] as usize;
                    let b_hi = (self.sc.hi[hi - 1] as usize).min(self.src.len());
                    if b_lo <= b_hi {
                        let s: String = String::from_utf8_lossy(&self.src[b_lo..b_hi])
                            .split_whitespace()
                            .collect::<Vec<_>>()
                            .join(" ");
                        ty_texts.push(s);
                    }
                }
            }
        }
        let desc = if self.flags(imp) & ast::F_TRAIT != 0 && ty_texts.len() >= 2 {
            format!("impl({} for {})", ty_texts[0], ty_texts[1])
        } else if let Some(t0) = ty_texts.first() {
            format!("impl({t0})")
        } else {
            "impl".to_owned()
        };
        Self::qual_path(prefix, &desc)
    }

    /// Scans the token slice `blo..bhi` of a `FN_BODY` to reject bodies containing macro definitions, item-exporting
    /// attributes, `#[cfg]`/`#[cfg_attr]`, or out-of-line `mod` declarations.
    fn body_is_pure_editable(&self, blo: usize, bhi: usize) -> bool {
        for i in blo..bhi {
            let k = self.sc.kind[i];
            if k == tk::IDENT {
                let txt = self.sc.sym_text(self.src, self.sc.aux[i]);
                if txt == b"macro_rules" && i + 1 < bhi && self.sc.kind[i + 1] == tk::PUNCT && self.sc.aux[i + 1] == b'!' as u32 {
                    return false;
                }
                if txt == b"mod" && i + 1 < bhi && self.sc.kind[i + 1] == tk::IDENT {
                    return false;
                }
                if matches!(
                    txt,
                    b"macro_export"
                        | b"no_mangle"
                        | b"export_name"
                        | b"link_section"
                        | b"global_allocator"
                        | b"panic_handler"
                        | b"test"
                        | b"bench"
                        | b"cfg"
                        | b"cfg_attr"
                ) {
                    // Reject if inside an attribute `#[...]` / `#![...]`.
                    if i >= blo + 2
                        && ((self.sc.kind[i - 1] == tk::OPEN_BRACKET && self.sc.kind[i - 2] == tk::PUNCT && self.sc.aux[i - 2] == b'#' as u32)
                            || (i >= blo + 3
                                && self.sc.kind[i - 1] == tk::OPEN_BRACKET
                                && self.sc.kind[i - 2] == tk::PUNCT
                                && self.sc.aux[i - 2] == b'!' as u32
                                && self.sc.kind[i - 3] == tk::PUNCT
                                && self.sc.aux[i - 3] == b'#' as u32))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Hashes tokens `lo..hi`, replacing each disjoint `[s_lo, s_hi)` skip range with a fixed sentinel so byte offsets
/// and body edits never perturb signature hashes.
fn hash_tokens_skipping(sc: &Scratch, src: &[u8], lo: usize, hi: usize, skip: &[(u32, u32)]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut i = lo;
    let mut s = 0usize;
    while s < skip.len() && (skip[s].1 as usize) <= lo {
        s += 1;
    }
    while i < hi {
        if s < skip.len() && i == skip[s].0 as usize {
            // Fixed sentinel for an editable function body.
            mix_u64(&mut h, 0xB0D7_B0D7_B0D7_B0D7u64);
            i = (skip[s].1 as usize).min(hi);
            s += 1;
            continue;
        }
        let k = sc.kind[i];
        let fl = sc.flags[i];
        let t_lo = sc.lo[i] as usize;
        let t_hi = (sc.hi[i] as usize).min(src.len());
        mix_u64(&mut h, ((k as u64) << 8) | (fl as u64));
        if t_lo <= t_hi {
            mix_bytes(&mut h, &src[t_lo..t_hi]);
        }
        i += 1;
    }
    finish_hash(h)
}

// ── Compact binary persistence for `Vec<FileFingerprint>` ────────────────────────────────────────────────

impl FileFingerprint {
    /// Serializes a list of file fingerprints into a compact binary buffer (`CCFP\x00\x01`).
    pub fn to_bytes_all(fps: &[FileFingerprint]) -> Vec<u8> {
        let mut out = Vec::with_capacity(fps.len() * 128 + 32);
        out.extend_from_slice(&FINGERPRINT_MAGIC);
        out.extend_from_slice(&FINGERPRINT_SCHEMA.to_le_bytes());
        out.extend_from_slice(&(fps.len() as u32).to_le_bytes());
        for fp in fps {
            write_str(&mut out, &fp.path.to_string_lossy());
            write_str(&mut out, &fp.crate_name);
            write_str(&mut out, &fp.mod_path);
            out.extend_from_slice(&fp.content_hash.to_le_bytes());
            out.extend_from_slice(&fp.file_sig_hash.to_le_bytes());
            let flags = (u8::from(fp.has_macro_export)) | (u8::from(fp.parse_error) << 1);
            out.push(flags);
            out.extend_from_slice(&(fp.items.len() as u32).to_le_bytes());
            for it in &fp.items {
                write_str(&mut out, &it.item_path);
                out.extend_from_slice(&it.kind.to_le_bytes());
                out.extend_from_slice(&it.sig_hash.to_le_bytes());
                let iflags = u8::from(it.body_hash.is_some())
                    | (u8::from(it.is_generic) << 1)
                    | (u8::from(it.is_inline_attr) << 2)
                    | (u8::from(it.is_pub) << 3);
                out.push(iflags);
                if let Some(bh) = it.body_hash {
                    out.extend_from_slice(&bh.to_le_bytes());
                    let (lo, hi) = it.body_span.unwrap_or((0, 0));
                    out.extend_from_slice(&lo.to_le_bytes());
                    out.extend_from_slice(&hi.to_le_bytes());
                }
            }
        }
        let csum = content_hash(&out);
        out.extend_from_slice(&csum.to_le_bytes());
        out
    }

    /// Deserializes a list of file fingerprints produced by [`FileFingerprint::to_bytes_all`].
    pub fn from_bytes_all(bytes: &[u8]) -> Result<Vec<FileFingerprint>, String> {
        if bytes.len() < 22 || bytes[..6] != FINGERPRINT_MAGIC {
            return Err("invalid fingerprint table magic".into());
        }
        let body_len = bytes.len() - 8;
        let stored_csum = u64::from_le_bytes(bytes[body_len..].try_into().unwrap());
        if content_hash(&bytes[..body_len]) != stored_csum {
            return Err("fingerprint table checksum mismatch".into());
        }
        let mut pos = 6usize;
        let schema = read_u32(bytes, &mut pos, body_len)?;
        if schema != FINGERPRINT_SCHEMA {
            return Err(format!("unsupported fingerprint schema {schema}"));
        }
        let n_files = read_u32(bytes, &mut pos, body_len)? as usize;
        let mut fps = Vec::with_capacity(n_files);
        for _ in 0..n_files {
            let path = PathBuf::from(read_str(bytes, &mut pos, body_len)?);
            let crate_name = read_str(bytes, &mut pos, body_len)?;
            let mod_path = read_str(bytes, &mut pos, body_len)?;
            let content_hash = read_u64(bytes, &mut pos, body_len)?;
            let file_sig_hash = read_u64(bytes, &mut pos, body_len)?;
            let flags = read_u8(bytes, &mut pos, body_len)?;
            let n_items = read_u32(bytes, &mut pos, body_len)? as usize;
            let mut items = Vec::with_capacity(n_items);
            for _ in 0..n_items {
                let item_path = read_str(bytes, &mut pos, body_len)?;
                let kind = read_u16(bytes, &mut pos, body_len)?;
                let sig_hash = read_u64(bytes, &mut pos, body_len)?;
                let iflags = read_u8(bytes, &mut pos, body_len)?;
                let (body_hash, body_span) = if iflags & 1 != 0 {
                    let bh = read_u64(bytes, &mut pos, body_len)?;
                    let lo = read_u32(bytes, &mut pos, body_len)?;
                    let hi = read_u32(bytes, &mut pos, body_len)?;
                    (Some(bh), Some((lo, hi)))
                } else {
                    (None, None)
                };
                items.push(ItemFingerprint {
                    item_path,
                    kind,
                    sig_hash,
                    body_hash,
                    body_span,
                    is_generic: iflags & 2 != 0,
                    is_inline_attr: iflags & 4 != 0,
                    is_pub: iflags & 8 != 0,
                });
            }
            fps.push(FileFingerprint {
                path,
                crate_name,
                mod_path,
                content_hash,
                file_sig_hash,
                has_macro_export: flags & 1 != 0,
                parse_error: flags & 2 != 0,
                items,
            });
        }
        Ok(fps)
    }

    /// Saves a fingerprint table atomically to `path`.
    pub fn save_all(path: impl AsRef<Path>, fps: &[FileFingerprint]) -> Result<(), String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        let bytes = Self::to_bytes_all(fps);
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))
    }

    /// Loads a fingerprint table from `path`.
    pub fn load_all(path: impl AsRef<Path>) -> Result<Vec<FileFingerprint>, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::from_bytes_all(&bytes)
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u8(b: &[u8], pos: &mut usize, end: usize) -> Result<u8, String> {
    if *pos + 1 > end {
        return Err("unexpected EOF reading u8".into());
    }
    let v = b[*pos];
    *pos += 1;
    Ok(v)
}

fn read_u16(b: &[u8], pos: &mut usize, end: usize) -> Result<u16, String> {
    if *pos + 2 > end {
        return Err("unexpected EOF reading u16".into());
    }
    let v = u16::from_le_bytes(b[*pos..*pos + 2].try_into().unwrap());
    *pos += 2;
    Ok(v)
}

fn read_u32(b: &[u8], pos: &mut usize, end: usize) -> Result<u32, String> {
    if *pos + 4 > end {
        return Err("unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    Ok(v)
}

fn read_u64(b: &[u8], pos: &mut usize, end: usize) -> Result<u64, String> {
    if *pos + 8 > end {
        return Err("unexpected EOF reading u64".into());
    }
    let v = u64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    Ok(v)
}

fn read_str(b: &[u8], pos: &mut usize, end: usize) -> Result<String, String> {
    let len = read_u32(b, pos, end)? as usize;
    if *pos + len > end {
        return Err("unexpected EOF reading string".into());
    }
    let s = std::str::from_utf8(&b[*pos..*pos + len])
        .map_err(|e| format!("invalid utf-8 in fingerprint table: {e}"))?
        .to_owned();
    *pos += len;
    Ok(s)
}
