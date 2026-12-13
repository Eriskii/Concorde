//! The result of a load: global columns, tables and statistics. `FORMAT.md` documents every field.

use crate::cfgset::CfgSet;
use crate::columns::Col;
use crate::modpath::DirCtx;
use crate::symbols::SymTab;
use concorde_lex::cpu::SrcRegion;
use std::path::PathBuf;
use std::sync::Arc;

/// Virtual-memory reservations. Untouched pages cost nothing, so these are generous; exceeding one is an error
/// that names it (never a silent cap).
#[derive(Clone, Copy, Debug)]
pub struct Capacity {
    pub src_bytes: usize,
    pub tokens: usize,
    pub nodes: usize,
    pub symbols: usize,
}

impl Default for Capacity {
    fn default() -> Self {
        // The std graph without stdarch/portable-simd is 17 MB, 2.2M tokens, 0.47M nodes, 28k symbols; with them
        // 25 MB, 3.7M tokens, 0.72M nodes, 43k symbols. The symbol table is sized to twice `symbols` slots and its
        // pages are touched at random, so a big reservation costs a page fault per 4096 symbols inserted.
        Self { src_bytes: 96 << 20, tokens: 16 << 20, nodes: 8 << 20, symbols: 256 << 10 }
    }
}

/// A user crate added on top of the std graph.
#[derive(Clone, Debug, Default)]
pub struct UserCrate {
    pub name: String,
    pub root: PathBuf,
    pub edition: u16,
    /// rustc's defaults for an unoptimized build: `debug_assertions`, `overflow_checks`, `ub_checks`.
    pub debug: bool,
    pub features: Vec<String>,
    /// Extra `--cfg` flags in `key` / `key=value` form.
    pub cfgs: Vec<String>,
}

/// A library crate compiled from source into the same build (`--extern`, an aux crate of a test): crate id
/// `STD_GRAPH.len() + i` for `LoadOptions::libs[i]`, before the user crate (always the last crate).
#[derive(Clone, Debug, Default)]
pub struct LibCrate {
    pub krate: UserCrate,
    /// `(extern name, index in LoadOptions::libs)` of the libraries this one depends on.
    pub externs: Vec<(String, usize)>,
    /// What `env!` / `option_env!` read in this crate before the process environment (its build's `CARGO_*`,
    /// `OUT_DIR`, ...).
    pub env: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// `<sysroot>/lib/rustlib/src/rust/library`.
    pub library: PathBuf,
    pub user: Option<UserCrate>,
    /// Library crates of the build besides the std graph, each compiled from source like every other crate.
    pub libs: Vec<LibCrate>,
    /// `(extern name, index in libs)`: the libraries the user crate names (`--extern`, an aux crate).
    pub user_externs: Vec<(String, usize)>,
    /// Load the std graph (default). Without it only the user crate is read (for tools and tests).
    pub std: bool,
    /// Record `core_arch` / `core_simd` without reading them (`graph::LAZY_MODULES`). Off by default: a build compiles
    /// the whole std graph; for tools and tests that do not need those modules.
    pub lazy: bool,
    /// Also read the Markdown behind `#[doc = include_str!(..)]` (documentation text nothing compiles).
    pub doc_includes: bool,
    /// Also load `proc_macro` and `rustc_literal_escaper`.
    pub proc_macro: bool,
    /// Also load libtest (`test`, `getopts`, `rustc_std_workspace_std`): the user crate says `extern crate test`.
    pub test: bool,
    /// Place each level in the global columns on a background thread while the next level is read and lexed
    /// (default); `false` places it before going on, for measuring.
    pub overlap_placement: bool,
    /// Load with the streaming loader (default): one job on one pool, files lexed, walked, parsed and placed as they
    /// are found. `false` loads level by level (the slower, exact reference; also what the streaming loader falls
    /// back to when its discovery on tokens disagrees with the arena's).
    pub stream: bool,
    /// Streaming loader: a file of at least this many bytes is lexed and parsed in pieces on several workers
    /// (`stream/split.rs`); 0 never splits. Default 512 KiB (`CONCORDE_LOAD_SPLIT` overrides it, for measuring).
    pub split_bytes: usize,
    pub capacity: Capacity,
}

impl LoadOptions {
    pub fn new(library: impl Into<PathBuf>) -> Self {
        Self {
            library: library.into(),
            user: None,
            libs: Vec::new(),
            user_externs: Vec::new(),
            std: true,
            lazy: false,
            doc_includes: false,
            proc_macro: false,
            test: false,
            overlap_placement: true,
            stream: true,
            split_bytes: std::env::var("CONCORDE_LOAD_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(512 << 10),
            capacity: Capacity::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileKind {
    /// A crate root.
    Root,
    /// The file of a `mod name;`.
    Module,
    /// A file brought in by `include!`.
    Include,
}

pub struct FileRow {
    pub crate_id: u16,
    pub kind: FileKind,
    /// The module whose items the file holds (for an include, the module of the including file).
    pub module: u32,
    /// For an include, the including file.
    pub includer: u32,
    pub level: u16,
    pub path: PathBuf,
}

/// An `include_str!` / `include_bytes!` target, read but not lexed.
pub struct DataFile {
    pub path: PathBuf,
    pub includer: u32,
    pub bytes: Vec<u8>,
}

pub struct CrateRow {
    pub name: String,
    pub edition: u16,
    pub user: bool,
    pub root_file: u32,
    pub root_module: u32,
    /// `(extern name, crate id)` of each dependency.
    pub deps: Vec<(String, u16)>,
    pub env: Vec<(String, String)>,
    /// The enabled cfgs in `key` / `key=value` form.
    pub cfgs: Vec<String>,
}

pub struct ModuleRow {
    pub crate_id: u16,
    /// Parent module, `NONE` for a crate root.
    pub parent: u32,
    /// Global symbol id of the name, `NONE` for a crate root.
    pub name: u32,
    /// File containing the declaration (`NONE` for a crate root) and the global arena index of its `MOD` node
    /// (`NONE` for a root and for declarations inside `cfg_if!` / `cfg_select!` branches), with the global token
    /// index of the `mod` keyword.
    pub decl_file: u32,
    pub decl_node: u32,
    pub decl_tok: u32,
    /// The file holding the module's items: its own file for file modules, the declaring file for inline ones;
    /// `NONE` while a lazy module is unread and for cfg-false modules.
    pub body_file: u32,
    /// `found::mflag` bits.
    pub flags: u8,
}

/// A selected `cfg_if!` / `cfg_select!` branch (global indices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BranchRow {
    /// The `MACRO_CALL` node, or `NONE` for a call inside another call's branch.
    pub call_node: u32,
    /// Tokens of the branch's contents (inside its braces); `0..0` if no branch holds.
    pub tok_lo: u32,
    pub tok_hi: u32,
}

/// A problem found while loading that does not stop it: a parse error, a malformed `cfg`, ...
#[derive(Clone, Debug)]
pub struct Diag {
    pub file: u32,
    /// Global token index, or `NONE`.
    pub token: u32,
    pub message: String,
}

/// Wall time of each phase of one level, in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct LevelStats {
    pub level: usize,
    pub files: usize,
    pub bytes: usize,
    pub tokens: usize,
    pub nodes: usize,
    /// Probing for files (`stat`), assigning places in the source buffer.
    pub resolve_ms: f64,
    /// Reading the files and lexing them.
    pub lex_ms: f64,
    pub parse_ms: f64,
    /// cfg stripping, module and include discovery.
    pub analyze_ms: f64,
    /// Placing the level in the global columns.
    pub merge_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    pub levels: Vec<LevelStats>,
    /// Setup before level 0 (columns, pools, grammar).
    pub setup_ms: f64,
    pub total_ms: f64,
    pub cfg_errors: u32,
    pub doc_includes_skipped: u32,
    /// Where the time went in a streaming load (`None` for a level-by-level one).
    pub stream: Option<crate::stream::StreamStats>,
}

/// Everything the loader keeps to continue (lazy modules).
pub(crate) struct State {
    pub opts: LoadOptions,
    pub crate_cfg: Vec<CfgSet>,
    pub file_cx: Vec<FileState>,
    pub lazy: Vec<LazyEntry>,
    /// Modules whose name has no symbol yet (declared by a macro): `(module id, name)`, resolved when every level
    /// that could mention the name is in.
    pub name_fixups: Vec<(u32, String)>,
    /// The placement of the previous level, still running on the parser's pool.
    pub inflight: Option<Inflight>,
    /// Whether `syms` has its hash index (the streaming loader does not build it; a later level-by-level load of a
    /// lazy module needs it).
    pub syms_indexed: bool,
}

/// A level being placed in the global columns by a background thread (see `Loaded::finish_merge`).
pub(crate) struct Inflight {
    pub handle: std::thread::JoinHandle<Result<(crate::merge::SymMap, f64), String>>,
    /// Index of the level's `LevelStats`.
    pub level: usize,
    /// Modules that wait for their name symbol: `(module id, batch-local symbol id)`.
    pub fixes: Vec<(u32, u32)>,
}

#[derive(Clone)]
pub(crate) struct FileState {
    pub dir: DirCtx,
    pub path: Vec<String>,
}

/// A recorded lazy module waiting for `Loaded::load_lazy`.
pub(crate) struct LazyEntry {
    pub module: u32,
    pub crate_id: u16,
    pub cands: Vec<(PathBuf, Option<String>)>,
    pub path: Vec<String>,
    pub done: bool,
}

/// The token, arena and symbol columns.
pub struct Columns {
    pub kind: Col<u8>,
    pub flags: Col<u8>,
    pub lo: Col<u32>,
    pub hi: Col<u32>,
    pub aux: Col<u32>,
    pub class: Col<u8>,
    pub tree_match: Col<u32>,
    pub strip: Col<u8>,
    pub head: Col<u32>,
    pub parent: Col<u32>,
    pub size: Col<u32>,
    pub tok_lo: Col<u32>,
    pub tok_hi: Col<u32>,
    pub payload: Col<u32>,
    pub mark: Col<u8>,
}

impl Columns {
    pub fn new(c: &Capacity) -> Result<Self, String> {
        let (t, n) = (c.tokens, c.nodes);
        Ok(Self {
            kind: Col::reserve(t)?,
            flags: Col::reserve(t)?,
            lo: Col::reserve(t)?,
            hi: Col::reserve(t)?,
            aux: Col::reserve(t)?,
            class: Col::reserve(t)?,
            tree_match: Col::reserve(t)?,
            strip: Col::reserve(t)?,
            head: Col::reserve(n)?,
            parent: Col::reserve(n)?,
            size: Col::reserve(n)?,
            tok_lo: Col::reserve(n)?,
            tok_hi: Col::reserve(n)?,
            payload: Col::reserve(n)?,
            mark: Col::reserve(n)?,
        })
    }
}

pub struct Loaded {
    /// All source files back to back, in file order (`file_start`), page-aligned.
    pub src: SrcRegion,
    pub src_len: usize,
    pub cols: Arc<Columns>,
    pub syms: Arc<SymTab>,
    pub n_tokens: usize,
    pub n_nodes: usize,
    pub files: Vec<FileRow>,
    /// `n_files + 1` byte offsets into `src`.
    pub file_start: Vec<u32>,
    /// `n_files + 1` token offsets.
    pub file_tok: Vec<u32>,
    /// Arena index of each file's `FILE` root, `NONE` for an empty file.
    pub file_node: Vec<u32>,
    /// Per file: `NONE` or the first delimiter error (the parser's `file_err`, token index made global).
    pub file_err: Vec<u32>,
    pub crates: Vec<CrateRow>,
    pub modules: Vec<ModuleRow>,
    pub branches: Vec<BranchRow>,
    pub data: Vec<DataFile>,
    pub diags: Vec<Diag>,
    /// `mod name;` declarations whose file is not there: `(module row, message)`. Not an error yet: rustc loads a
    /// module's file when expansion reaches the declaration, so an attribute macro that consumes the module around it
    /// (`#[attr] mod m { mod gone; }`) leaves it out; the front fails the build for each declaration expansion keeps.
    pub missing_mods: Vec<(u32, String)>,
    pub stats: LoadStats,
    pub(crate) st: State,
}

/// The token and arena columns handed over by `Loaded::take_columns`: each `Some` is the column's memory as a `Vec`
/// (with the whole reservation as capacity); each `None` stayed in the `Loaded` (copy it).
#[derive(Default)]
pub struct TakenColumns {
    pub kind: Option<Vec<u8>>,
    pub flags: Option<Vec<u8>>,
    pub lo: Option<Vec<u32>>,
    pub hi: Option<Vec<u32>>,
    pub aux: Option<Vec<u32>>,
    pub head: Option<Vec<u32>>,
    pub parent: Option<Vec<u32>>,
    pub size: Option<Vec<u32>>,
    pub tok_lo: Option<Vec<u32>>,
    pub tok_hi: Option<Vec<u32>>,
    pub payload: Option<Vec<u32>>,
}

impl Loaded {
    /// Hands the token and arena columns that the expander continues (`kind`, `flags`, `lo`, `hi`, `aux` and the six
    /// arena columns) over as `Vec`s, without copying them, when the process allocator can take their mappings
    /// (`Col::into_vec`). A column handed over is empty here afterwards: reading it through `Loaded` panics, and
    /// loading lazy modules into it fails.
    pub fn take_columns(&mut self) -> TakenColumns {
        let (t, n) = (self.n_tokens, self.n_nodes);
        let Some(c) = Arc::get_mut(&mut self.cols) else { return TakenColumns::default() };
        TakenColumns {
            kind: c.kind.into_vec(t),
            flags: c.flags.into_vec(t),
            lo: c.lo.into_vec(t),
            hi: c.hi.into_vec(t),
            aux: c.aux.into_vec(t),
            head: c.head.into_vec(n),
            parent: c.parent.into_vec(n),
            size: c.size.into_vec(n),
            tok_lo: c.tok_lo.into_vec(n),
            tok_hi: c.tok_hi.into_vec(n),
            payload: c.payload.into_vec(n),
        }
    }

    pub fn kind(&self) -> &[u8] {
        self.cols.kind.head(self.n_tokens)
    }
    pub fn flags(&self) -> &[u8] {
        self.cols.flags.head(self.n_tokens)
    }
    pub fn lo(&self) -> &[u32] {
        self.cols.lo.head(self.n_tokens)
    }
    pub fn hi(&self) -> &[u32] {
        self.cols.hi.head(self.n_tokens)
    }
    pub fn aux(&self) -> &[u32] {
        self.cols.aux.head(self.n_tokens)
    }
    pub fn class(&self) -> &[u8] {
        self.cols.class.head(self.n_tokens)
    }
    pub fn tree_match(&self) -> &[u32] {
        self.cols.tree_match.head(self.n_tokens)
    }
    pub fn strip(&self) -> &[u8] {
        self.cols.strip.head(self.n_tokens)
    }
    pub fn head(&self) -> &[u32] {
        self.cols.head.head(self.n_nodes)
    }
    pub fn parent(&self) -> &[u32] {
        self.cols.parent.head(self.n_nodes)
    }
    pub fn size(&self) -> &[u32] {
        self.cols.size.head(self.n_nodes)
    }
    pub fn tok_lo(&self) -> &[u32] {
        self.cols.tok_lo.head(self.n_nodes)
    }
    pub fn tok_hi(&self) -> &[u32] {
        self.cols.tok_hi.head(self.n_nodes)
    }
    pub fn payload(&self) -> &[u32] {
        self.cols.payload.head(self.n_nodes)
    }
    pub fn mark(&self) -> &[u8] {
        self.cols.mark.head(self.n_nodes)
    }
    pub fn sym_lo(&self) -> &[u32] {
        self.syms.sym_lo.head(self.syms.count())
    }
    pub fn sym_hi(&self) -> &[u32] {
        self.syms.sym_hi.head(self.syms.count())
    }
    /// The bytes of all loaded source files.
    /// The source bytes; not after `take_src`.
    pub fn src(&self) -> &[u8] {
        assert!(self.src.len() >= self.src_len, "the source buffer was taken (Loaded::take_src)");
        &self.src.bytes()[..self.src_len]
    }

    /// The source bytes as a `Vec` whose capacity is the whole mapping, handed to the process allocator
    /// (`concorde_cpu::big::adopt`, as `take_columns` does with the columns), so the next stage owns them without a
    /// copy. Afterwards `src` panics. `None`, and nothing changes, when the region is shared or the allocator cannot
    /// take the mapping.
    pub fn take_src(&mut self) -> Option<Vec<u8>> {
        let empty = concorde_lex::cpu::SrcRegion::alloc(0).ok()?;
        let region = match std::mem::replace(&mut self.src, empty).into_region() {
            Ok(r) => r,
            Err(shared) => {
                self.src = shared;
                return None;
            }
        };
        let (p, map_len) = region.into_raw_parts();
        if !concorde_cpu::big::adopt(p.as_ptr(), map_len) {
            // Not taken: a copy, and the mapping goes.
            // SAFETY: the mapping holds `map_len >= src_len` bytes written by the loader; it is ours to unmap.
            let v = unsafe { std::slice::from_raw_parts(p.as_ptr(), self.src_len) }.to_vec();
            unsafe { libc::munmap(p.as_ptr().cast(), map_len) };
            return Some(v);
        }
        // SAFETY: the allocator owns the mapping now; its first `src_len` bytes are the source.
        Some(unsafe { Vec::from_raw_parts(p.as_ptr(), self.src_len, map_len) })
    }
    pub fn n_files(&self) -> usize {
        self.files.len()
    }
    /// Text of symbol `id` (pre-seeded keywords that never occur come from the lexer's table).
    pub fn symbol_text(&self, id: u32) -> &[u8] {
        let (lo, hi) = (self.sym_lo()[id as usize], self.sym_hi()[id as usize]);
        if lo == u32::MAX {
            concorde_lex::sym::PRESEEDED.get(id as usize).map_or(&[][..], |s| s.as_bytes())
        } else {
            &self.src()[lo as usize..hi as usize]
        }
    }
}
