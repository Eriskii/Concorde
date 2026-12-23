//! The result of a load: global columns, tables and statistics. `FORMAT.md` documents every field.

use crate::cfgset::CfgSet;
use crate::columns::Col;
use crate::modpath::DirCtx;
use crate::symbols::SymTab;
use crate::target::TargetSpec;
use concorde_lex::cpu::SrcRegion;
use std::path::PathBuf;
use std::sync::Arc;

/// Virtual-memory reservations. Untouched pages cost nothing, so these are generous; exceeding one is an error
/// that names it (never a silent cap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Reserved compatibility flag (always loads the full graph eagerly).
    pub lazy: bool,
    /// Also read the Markdown behind `#[doc = include_str!(..)]` (documentation text nothing compiles).
    pub doc_includes: bool,
    /// Also load `proc_macro` and `rustc_literal_escaper`.
    pub proc_macro: bool,
    /// Also load libtest (`test`, `getopts`, `rustc_std_workspace_std`): the user crate says `extern crate test`.
    pub test: bool,
    /// Load with the streaming loader (default): one job on one pool, files lexed, walked, parsed and placed as they
    /// are found. `false` loads level by level (the slower, exact reference; also what the streaming loader falls
    /// back to when its discovery on tokens disagrees with the arena's).
    pub stream: bool,
    /// Streaming loader: a file of at least this many bytes is lexed and parsed in pieces on several workers
    /// (`stream/split.rs`); 0 never splits. Default 256 KiB.
    pub split_bytes: usize,
    /// Target triple / platform specification (default: `TargetSpec::HOST`, `aarch64-apple-darwin`).
    pub target: TargetSpec,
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
            stream: true,
            split_bytes: 128 << 10,
            target: TargetSpec::HOST,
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

#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
pub struct DataFile {
    pub path: PathBuf,
    pub includer: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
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
    /// `NONE` for cfg-false modules.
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

/// Internal loader state kept during a load.
pub(crate) struct State {
    pub opts: LoadOptions,
    pub crate_cfg: Vec<CfgSet>,
    pub file_cx: Vec<FileState>,
    /// Modules whose name has no symbol yet (declared by a macro): `(module id, name)`, resolved when every level
    /// that could mention the name is in.
    pub name_fixups: Vec<(u32, String)>,
    /// The placement of the previous level, still running on the parser's pool.
    pub inflight: Option<Inflight>,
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

macro_rules! col_accessors {
    ($($name:ident: $ty:ty, $len:ident;)*) => {
        $(
            pub fn $name(&self) -> &[$ty] {
                self.cols.$name.head(self.$len)
            }
        )*
    };
}

impl Loaded {
    col_accessors! {
        kind: u8, n_tokens; flags: u8, n_tokens; lo: u32, n_tokens; hi: u32, n_tokens;
        aux: u32, n_tokens; class: u8, n_tokens; tree_match: u32, n_tokens; strip: u8, n_tokens;
        head: u32, n_nodes; parent: u32, n_nodes; size: u32, n_nodes;
        tok_lo: u32, n_nodes; tok_hi: u32, n_nodes; payload: u32, n_nodes; mark: u8, n_nodes;
    }
    pub fn sym_lo(&self) -> &[u32] {
        self.syms.sym_lo.head(self.syms.count())
    }
    pub fn sym_hi(&self) -> &[u32] {
        self.syms.sym_hi.head(self.syms.count())
    }
    /// The bytes of all loaded source files.
    pub fn src(&self) -> &[u8] {
        &self.src.bytes()[..self.src_len]
    }
    pub fn n_files(&self) -> usize {
        self.files.len()
    }
    /// The target specification this load used.
    pub fn target(&self) -> TargetSpec {
        self.st.opts.target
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

    /// Reconstructs a lightweight metadata-only `Loaded` (used by `concorde-front` snapshot loading after `Expander`
    /// already owns the full token/source/symbol/arena columns).
    pub fn from_meta(meta: LoadedMeta) -> Result<Loaded, String> {
        let cap = Capacity {
            src_bytes: 4096,
            tokens: 1,
            nodes: 1,
            symbols: (concorde_lex::sym::FIRST_DYNAMIC as usize + 64).next_power_of_two(),
        };
        let mut opts = LoadOptions::new(meta.library);
        opts.target = meta.target;
        Ok(Loaded {
            src: SrcRegion::alloc(cap.src_bytes)?,
            src_len: meta.src_len,
            cols: Arc::new(Columns::new(&cap)?),
            syms: Arc::new(SymTab::new(cap.symbols)?),
            n_tokens: meta.n_tokens,
            n_nodes: meta.n_nodes,
            files: meta.files,
            file_start: meta.file_start,
            file_tok: meta.file_tok,
            file_node: meta.file_node,
            file_err: meta.file_err,
            crates: meta.crates,
            modules: meta.modules,
            branches: meta.branches,
            data: meta.data,
            diags: meta.diags,
            missing_mods: meta.missing_mods,
            stats: LoadStats::default(),
            st: State {
                opts,
                crate_cfg: Vec::new(),
                file_cx: Vec::new(),
                name_fixups: Vec::new(),
                inflight: None,
            },
        })
    }
}

/// Lightweight metadata of a [`Loaded`] output (everything downstream of `concorde-front::adapt` reads).
#[derive(Clone, Debug)]
pub struct LoadedMeta {
    pub library: PathBuf,
    pub target: TargetSpec,
    pub src_len: usize,
    pub n_tokens: usize,
    pub n_nodes: usize,
    pub files: Vec<FileRow>,
    pub file_start: Vec<u32>,
    pub file_tok: Vec<u32>,
    pub file_node: Vec<u32>,
    pub file_err: Vec<u32>,
    pub crates: Vec<CrateRow>,
    pub modules: Vec<ModuleRow>,
    pub branches: Vec<BranchRow>,
    pub data: Vec<DataFile>,
    pub diags: Vec<Diag>,
    pub missing_mods: Vec<(u32, String)>,
}
