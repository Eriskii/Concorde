//! The expansion driver: owns the token buffer, the arena and every compiled macro, and runs rounds of item-position
//! expansion. See `EXPAND.md`.
//!
//! Expansion results are *segments*: the tokens of every expansion of a round are appended to the token buffer,
//! parsed as one pseudo-file each, and the resulting nodes are appended to the arena with the root `FILE` node's
//! parent set to the node that was expanded (the `MACRO_CALL`, or the item carrying `#[derive]`). The node itself
//! stays; `exp_of` maps it to its expansion. Document order is the lexicographic order of ancestor chains
//! (file modules are linked to their `mod` declaration the same way), which is what macro scoping uses.

pub(crate) mod attrs;
mod body;
mod calls;
pub(crate) mod chain;
mod defer;
mod defs;
mod dfs;
pub(crate) mod files;
mod harness;
pub(crate) mod jobs;
mod merge;
mod outs;
mod round;
pub(crate) mod scope;
mod snapshot;
mod stage;
mod unknown;

use crate::arena::{Arena, NONE, k};
use crate::cfg::CfgSet;
use crate::expand::ExpandScratch;
use crate::hygiene::Hygiene;
use crate::program::Program;
use crate::tok::*;

pub(crate) use body::Piece;
pub use body::{BodyStats, LazyBody, StagedBodies};
pub use defer::{DeferKind, Deferred, TokRow};
pub use files::FileMeta;
pub use harness::HarnessCfg;
pub use merge::{copy_add_u32, copy_rebase_payload_u32, copy_shift_parents_u32};
pub(crate) use outs::{LastExpand, Out};
pub use round::RoundStats;
pub use scope::SavedUses;
pub use snapshot::{ExpanderPrivateRef, ExpanderSnapshotParts};
pub use stage::{DeferredPlans, DerivedLexed, DerivedTexts, StagePart, StagePlan};

#[derive(Clone)]
pub struct CrateInfo {
    pub name: String,
    pub edition: u16,
    /// The `FILE` node of the root file.
    pub root: u32,
    pub cfg: CfgSet,
    pub env: Vec<(String, String)>,
    /// `(name as written in the crate, crate id)`.
    pub deps: Vec<(String, u16)>,
}

/// Symbol ids of the names the driver looks for.
#[derive(Default, Clone, Copy)]
pub struct Names {
    pub cfg: u32,
    pub cfg_attr: u32,
    pub derive: u32,
    pub derive_const: u32,
    pub macro_use: u32,
    pub macro_export: u32,
    pub builtin_macro: u32,
    pub path: u32,
    pub doc: u32,
    pub bench: u32,
}

#[derive(Clone)]
pub struct MacroInfo {
    pub name: u32,
    pub crate_id: u16,
    pub def_node: u32,
    pub exported: bool,
    /// `#[macro_export(local_inner_macros)]`: bare macro calls emitted by this macro's body resolve
    /// in `crate_id` first (as if written `$crate::name!`).
    pub local_inner_macros: bool,
    /// `crate::builtins::BI_*`, 0 for an ordinary macro.
    pub builtin: u32,
    pub opaque: bool,
    /// The macros of the definition's attribute rules and derive rules (`compile::compile_macro`; `NONE`: it has
    /// none). Those macros have entries of their own here (same name, crate and definition, not exported), which
    /// no name lookup finds: an attribute or derive path resolves to the definition's macro, then takes these.
    pub attr: u32,
    pub derive: u32,
}

#[derive(Clone, Debug)]
pub struct Diag {
    pub node: u32,
    pub msg: String,
}

/// A parse error of a body or of a macro's output.
#[derive(Clone, Debug)]
pub struct SyntaxError {
    /// Global token where the parser stopped (for an output, it may be past the output's last token).
    pub token: u32,
    /// The macro call whose output failed to parse; `NONE` for a body.
    pub call: u32,
    pub message: String,
}

#[derive(Clone, Copy, Debug)]
pub struct Exp {
    /// The expanded node.
    pub node: u32,
    /// `NONE` for a derive.
    pub macro_id: u32,
    /// Output tokens.
    pub lo: u32,
    pub hi: u32,
    /// Root `FILE` node of the parsed output, `NONE` if it is empty.
    pub root: u32,
    pub arm: u32,
    /// Hygiene contexts of the macro's definition tokens in this expansion (`ctx_base + class`) and the argument
    /// tokens, so a deferred body can be transcribed again.
    pub ctx_base: u32,
    pub args: (u32, u32),
}

/// What the expander may skip or leave for later.
#[derive(Clone, Copy, Debug)]
pub struct ExpandOptions {
    /// Leave the bodies of functions written in item-position templates (and of derived methods) out of the
    /// output; they are produced by `materialize_bodies` when something asks for them.
    pub defer_bodies: bool,
    /// Expand a round's `macro_rules!` calls and their chained calls depth first (`dfs.rs`), not wave by wave (the
    /// same result: `tests/depth_first.rs` compares the two).
    pub depth_first: bool,
    /// Target architecture is `x86_64` (threaded from `concorde-front` via `TargetSpec::arch`; also detected per
    /// crate from `target_arch="x86_64"` cfg).
    pub target_x86_64: bool,
}

impl Default for ExpandOptions {
    fn default() -> Self {
        ExpandOptions { defer_bodies: true, depth_first: true, target_x86_64: false }
    }
}

pub type ModResolverFn = Box<dyn FnMut(&Expander, u32) -> Option<u32> + Send>;

/// Maps a `mod name;` declaration to the root `FILE` node of a loaded file. A lock makes it `Sync`, so that
/// `&Expander` can be shared by the parallel phases (which never call it).
pub struct ModResolver(std::sync::Mutex<ModResolverFn>);

impl ModResolver {
    pub fn new(f: impl FnMut(&Expander, u32) -> Option<u32> + Send + 'static) -> ModResolver {
        ModResolver(std::sync::Mutex::new(Box::new(f)))
    }
}

pub struct Expander {
    pub toks: Toks,
    pub src: Source,
    pub syms: Symbols,
    pub arena: Arena,
    /// Per node: set for cfg-stripped nodes and everything below them.
    pub dead: Vec<u8>,
    pub hyg: Hygiene,
    pub prog: Program,
    pub macros: Vec<MacroInfo>,
    pub crates: Vec<CrateInfo>,
    pub names: Names,
    pub expansions: Vec<Exp>,
    pub exp_of: concorde_cpu::FxMap<u32, u32>,
    /// Non-macro statement/expression nodes (`arena::is_non_macro_stmt_or_expr`) present in `exp_of` (e.g. replaced
    /// by a proc-macro attribute on a statement or expression). Almost always empty, letting body flattening skip
    /// probing the multi-MiB `exp_of` table on millions of plain AST nodes.
    pub body_attr_exps: concorde_cpu::FxSet<u32>,
    pub diags: Vec<Diag>,
    /// The parse errors among `diags`: a unit that fails to parse leaves nodes whose subtree sizes are not
    /// consistent, so an arena with any of these must not be spliced (`concorde-front` stops).
    pub syntax_errors: Vec<SyntaxError>,
    pub stats: Vec<RoundStats>,
    /// `format_args!` records; `E_FORMAT_ARGS` nodes index into it.
    pub formats: Vec<crate::builtins::FormatArgs>,
    pub(crate) last_format: Option<u32>,
    /// Inline `asm!` records; `__concorde_asm_id` blocks index into it.
    pub inline_asms: Vec<crate::builtins::asm::InlineAsm>,
    pub opts: ExpandOptions,
    /// Worker threads for the parallel phases (the process-wide pool unless replaced).
    pub pool: &'static concorde_cpu::Pool,
    pub(crate) last: LastExpand,
    /// Function bodies left out of expansion outputs, sorted by the token index of their placeholder `{`.
    pub deferred: Vec<Deferred>,
    /// Repetition indices and counts of the deferred regions (`DeferKind::Rules::stack` points here).
    pub(crate) defer_stack: Vec<u32>,
    /// Deferred body -> token range of its materialized tokens (`{ .. }`).
    pub(crate) materialized: concorde_cpu::FxMap<u32, (u32, u32)>,
    /// Body leaf -> root `FILE` of its parsed copy, and the macro invocations found inside parsed bodies.
    pub body_root: concorde_cpu::FxMap<u32, u32>,
    pub(crate) body_pending: Vec<u32>,
    /// Loaded files by start offset (for positions and `include!`).
    pub files: Vec<FileMeta>,
    /// The user crate's root file as loaded (canonical) and as named on the command line: `file!` shows the user's
    /// files the way rustc does, by the name given (`display_path`).
    pub user_root: Option<(std::path::PathBuf, String)>,
    /// The same for the library crates compiled from source with the user crate (`--extern`, aux crates).
    pub lib_roots: Vec<(std::path::PathBuf, String)>,
    /// Crates whose `env!` / `option_env!` read their `CrateInfo::env` only, not this process's environment: the
    /// libraries, whose env is that of their own build (rustc reads the environment when it compiles a crate).
    pub env_sealed: Vec<u16>,
    /// `use` leaves that rename (`use std::unreachable as never;`), by crate and new name, over the arena as far as it
    /// was scanned: where a macro name no definition has is looked up (`scope.rs`, `renamed`).
    pub(crate) renames: std::sync::RwLock<scope::Renames>,
    /// Epoch-keyed sharded macro resolution cache (`scope.rs`), invalidated automatically when `macros.len()` or
    /// `renames.rev` changes.
    pub(crate) resolve_cache: scope::ResolveCache,
    root_crate: concorde_cpu::FxMap<u32, u16>,
    pub(crate) crate_by_name: concorde_cpu::FxMap<String, u16>,
    by_name: concorde_cpu::FxMap<u32, Vec<u32>>,
    /// Definitions per `(crate_id, name)` so local resolution avoids scanning every crate in `by_name`.
    local_defs: concorde_cpu::FxMap<(u16, u32), Vec<u32>>,
    /// Single-cache-line 512-bit bloom filter over `(crate_id, name)` keys in `local_defs` so the ~98% of bare macro
    /// lookups with no crate-local `macro_rules!`/`macro` 2.0 skip the `FxMap` hash probe before hitting L1 memo.
    local_defs_bloom: [u64; 8],
    exports: concorde_cpu::FxMap<(u16, u32), u32>,
    pub(crate) pending: Vec<u32>,
    pub(crate) derive_pending: Vec<u32>,
    scr: ExpandScratch,
    /// Links `mod name;` declarations to preloaded files (see `link_file`).
    pub mod_resolver: Option<ModResolver>,
    scanned: usize,
    linked: Vec<u32>,
    /// `mod name;` declarations a macro wrote that no preloaded file matches, for `load_macro_mods`; and the arena
    /// length as loaded (the nodes after it are macro outputs).
    unlinked: Vec<u32>,
    n_loaded: usize,
    /// Such a `mod name;` node -> the root `FILE` node of its file as `load_macro_mods` parsed it (the splice emits
    /// its items as an inline module's).
    pub mod_root: concorde_cpu::FxMap<u32, u32>,
    /// For derive text and `include!`: created on first use; `lexer1` (one thread, no pool job) for small texts.
    pub(crate) lexer: Option<concorde_lex::cpu::CpuLexer>,
    pub(crate) lexer1: Option<concorde_lex::cpu::CpuLexer>,
    /// Lazy parallel `CpuLexer` for `stage::lex_derived_texts` (runs beside `ex.pool` without contending on
    /// `ex.pool.job_lock`, and released by `release_scratch` so its `~48 MiB` arenas + threads never leak past front).
    pub(crate) derive_lexer: std::sync::Mutex<Option<concorde_lex::cpu::CpuLexer>>,
    /// Proc macros (`crate::procmacro`): the host and the stub crates, when the program has any.
    pub pm: Option<Box<crate::procmacro::ProcMacros>>,
    /// Names of the `macro_rules!` with attribute rules and with derive rules (`attrs.rs`: a quick test before
    /// resolving an attribute's or a derive's path).
    pub(crate) attr_rule_names: concorde_cpu::FxSet<u32>,
    pub(crate) derive_rule_names: concorde_cpu::FxSet<u32>,
    /// `attr_rule_names.len()` when the scan last looked for attribute macros (`attr_scan`).
    attr_names_scanned: usize,
    /// `Renames::mod_rev` when `attr_scan` last ran across the arena (so module-level macro-emitted `use`s re-scan).
    pub(crate) attr_uses_rev: u64,
    /// Lower node bound for full `attr_scan` rescans (`prefix_arena_len` on snapshot builds, skipping upstream crates
    /// that were already fully expanded before downstream crates loaded).
    pub(crate) attr_scan_floor: usize,
    /// Items with an attribute naming an attribute macro, found by the scan, not expanded yet.
    pub(crate) attr_pending: Vec<u32>,
    /// Built-in derive helper attribute bitmask (`default`, `pointee`, `coerce_shared`) recorded on items whose
    /// `#[derive(...)]` ran before a following attribute macro (`derives_before`) so re-emitted items keep them inert.
    pub(crate) builtin_item_helpers: concorde_cpu::FxMap<u32, u8>,
    /// Semantic `k::ATTR` nodes (`link_name`, `export_name`, `link_section`, `path`, `unsafe`, `cfg_attr`) whose
    /// value contains a macro invocation (`= ...!(...)`) pending eager expansion.
    pub(crate) attr_value_pending: Vec<u32>,
    /// Per crate: `#![feature(generic_assert)]` (`builtins/asserting.rs`), read on the first `assert!`.
    pub(crate) generic_assert: std::sync::OnceLock<Vec<bool>>,
    /// The workers' scratch of the depth-first rounds (`dfs.rs`), kept from round to round.
    pub(crate) lanes: Vec<dfs::Lane>,
    /// Per-worker reusable arenas for body macro planning (`calls.rs`), kept across body rounds and freed in
    /// [`release_scratch`](Self::release_scratch).
    pub(crate) body_worker_arenas: Vec<calls::WorkerArena>,
    /// Tracked background drop / prefault threads (joined explicitly before returning from `front` and on drop).
    bg_drops: BgDrops,
    /// Monotonic counter incremented whenever item-level expansion inputs change (new calls, derives, attrs, macros,
    /// `use`s, kills, or proc-macro hold state). When `round()` finishes with no progress it records `quiescent_epoch`
    /// so subsequent `expand_in_bodies` calls skip redundant scans in O(1).
    pub(crate) item_epoch: u64,
    pub(crate) quiescent_epoch: u64,
    /// The attributes that are not built in (`unknown.rs`).
    pub(crate) odd_attrs: unknown::OddAttrs,
    /// Lazy caches for O(1) `line!()`, `file!()`, and `module_path!()` expansion (`files.rs`). Not serialized.
    pub(crate) loc_cache: files::LocCache,
    /// True once `Front::into_world()` has committed a final world (`limit.is_none()`), allowing
    /// `prepare_sig_consts` to release all macro lookup tables (`renames`, `by_name`, `local_defs`, `exports`, etc.)
    /// as soon as signature anon-const expansion finishes. Not serialized.
    pub(crate) final_world: bool,
}

/// Joinable background helper threads (memory drops, prefaults); joined automatically when dropped so no detached
/// thread can outlive the expander and race process exit.
#[derive(Default)]
struct BgDrops(Vec<std::thread::JoinHandle<()>>);

impl BgDrops {
    fn push(&mut self, h: std::thread::JoinHandle<()>) {
        let mut i = 0;
        while i < self.0.len() {
            if self.0[i].is_finished() {
                let _ = self.0.swap_remove(i).join();
            } else {
                i += 1;
            }
        }
        self.0.push(h);
    }

    fn join_all(&mut self) {
        for h in self.0.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for BgDrops {
    fn drop(&mut self) {
        self.join_all();
    }
}

pub struct ExpandInput {
    pub toks: Toks,
    pub src: Source,
    pub syms: Symbols,
    pub arena: Arena,
    pub crates: Vec<CrateInfo>,
}

impl Expander {
    pub fn new(inp: ExpandInput) -> Expander {
        let ExpandInput { toks, src, mut syms, arena, crates } = inp;
        let mut src = src;
        let mut find = |s: &str| syms.intern(&mut src, s.as_bytes());
        let names = Names {
            cfg: find("cfg"),
            cfg_attr: find("cfg_attr"),
            derive: find("derive"),
            derive_const: find("derive_const"),
            macro_use: find("macro_use"),
            macro_export: find("macro_export"),
            builtin_macro: find("rustc_builtin_macro"),
            path: find("path"),
            doc: find("doc"),
            bench: find("bench"),
        };
        let root_crate = crates.iter().enumerate().map(|(i, c)| (c.root, i as u16)).collect();
        let mut crate_by_name = concorde_cpu::FxMap::with_capacity_and_hasher(crates.len(), Default::default());
        for (i, c) in crates.iter().enumerate() {
            crate_by_name.entry(c.name.clone()).or_insert(i as u16);
        }
        let n = arena.len();
        Expander {
            toks,
            src,
            syms,
            arena,
            dead: vec![0; n],
            hyg: Hygiene::default(),
            prog: Program::default(),
            macros: vec![],
            crates,
            names,
            expansions: vec![],
            exp_of: Default::default(),
            body_attr_exps: Default::default(),
            diags: vec![],
            syntax_errors: vec![],
            stats: vec![],
            formats: vec![],
            last_format: None,
            inline_asms: vec![],
            opts: ExpandOptions::default(),
            pool: concorde_cpu::shared_pool(),
            last: LastExpand::default(),
            deferred: vec![],
            defer_stack: vec![],
            materialized: Default::default(),
            body_root: Default::default(),
            body_pending: vec![],
            files: vec![],
            user_root: None,
            lib_roots: vec![],
            env_sealed: vec![],
            renames: Default::default(),
            resolve_cache: Default::default(),
            root_crate,
            crate_by_name,
            by_name: Default::default(),
            local_defs: Default::default(),
            local_defs_bloom: [0u64; 8],
            exports: Default::default(),
            pending: vec![],
            derive_pending: vec![],
            scr: ExpandScratch::default(),
            mod_resolver: None,
            scanned: 0,
            linked: vec![],
            unlinked: vec![],
            n_loaded: n,
            mod_root: Default::default(),
            lexer: None,
            lexer1: None,
            derive_lexer: std::sync::Mutex::new(None),
            pm: None,
            attr_rule_names: Default::default(),
            derive_rule_names: Default::default(),
            attr_names_scanned: 0,
            attr_uses_rev: 0,
            attr_scan_floor: 0,
            attr_pending: vec![],
            builtin_item_helpers: Default::default(),
            attr_value_pending: vec![],
            generic_assert: Default::default(),
            lanes: vec![],
            body_worker_arenas: vec![],
            bg_drops: BgDrops::default(),
            item_epoch: 1,
            quiescent_epoch: 0,
            odd_attrs: Default::default(),
            loc_cache: Default::default(),
            final_world: false,
        }
    }

    #[inline]
    pub(crate) fn bump_item_epoch(&mut self) {
        self.item_epoch = self.item_epoch.wrapping_add(1);
    }

    /// Sets the lower arena node bound for full `attr_scan` rescans (e.g. `prefix_arena_len` on restored snapshots so
    /// already-expanded upstream crates are never rescanned when downstream workspace crates emit `use` items).
    pub fn set_attr_scan_floor(&mut self, floor: usize) {
        self.attr_scan_floor = floor;
    }

    /// Inserts `(node -> idx)` into `exp_of`, recording `node` in `body_attr_exps` when it is a non-macro statement
    /// or expression (an attribute-macro replacement inside a body).
    #[inline]
    pub(crate) fn insert_exp_of(&mut self, node: u32, idx: u32) {
        self.exp_of.insert(node, idx);
        if (node as usize) < self.arena.len() && crate::arena::is_non_macro_stmt_or_expr(self.arena.kind(node as usize))
        {
            self.body_attr_exps.insert(node);
        }
    }

    /// Registers a background helper thread (drop / prefault) to be joined before `front` completes (and on drop).
    pub fn push_bg_drop(&mut self, h: std::thread::JoinHandle<()>) {
        self.bg_drops.push(h);
    }

    /// Joins all tracked background helper threads.
    pub fn join_bg_drops(&mut self) {
        self.bg_drops.join_all();
    }

    pub fn is_dead(&self, n: usize) -> bool {
        self.dead[n] != 0
    }

    /// A copy of the read-only tables lowering reads (`toks`, `src`, `syms`, `arena`, `dead`, `hyg`, `macros`,
    /// `crates`, `formats`, `inline_asms`, `files`), for readers that go on while the expander does: the macro host's
    /// lowering of a shared world, beside the program's front (concorde-driver `pm/share.rs`). Skips expansion-only
    /// tables (`prog`, `syms.index`, macro/expansion maps) and clones the large column arrays across 3 scoped threads.
    pub fn reading_copy(&self) -> Expander {
        let (toks, arena, (src, dead, hyg, syms)) = if self.arena.len() >= (1 << 16) {
            std::thread::scope(|s| {
                let h_toks = s.spawn(|| self.toks.clone());
                let h_arena = s.spawn(|| self.arena.clone());
                let rest = (self.src.clone(), self.dead.clone(), self.hyg.clone(), self.syms.clone_tables());
                (
                    h_toks.join().expect("reading_copy toks panicked"),
                    h_arena.join().expect("reading_copy arena panicked"),
                    rest,
                )
            })
        } else {
            (
                self.toks.clone(),
                self.arena.clone(),
                (self.src.clone(), self.dead.clone(), self.hyg.clone(), self.syms.clone_tables()),
            )
        };
        Expander {
            toks,
            src,
            syms,
            arena,
            dead,
            hyg,
            prog: Program::default(),
            macros: self.macros.clone(),
            crates: self.crates.clone(),
            names: self.names,
            expansions: vec![],
            exp_of: Default::default(),
            body_attr_exps: Default::default(),
            diags: vec![],
            syntax_errors: vec![],
            stats: vec![],
            formats: self.formats.clone(),
            last_format: self.last_format,
            inline_asms: self.inline_asms.clone(),
            opts: self.opts,
            pool: self.pool,
            last: LastExpand::default(),
            deferred: vec![],
            defer_stack: vec![],
            materialized: Default::default(),
            body_root: Default::default(),
            body_pending: vec![],
            files: self.files.clone(),
            user_root: self.user_root.clone(),
            lib_roots: self.lib_roots.clone(),
            env_sealed: self.env_sealed.clone(),
            renames: Default::default(),
            resolve_cache: Default::default(),
            root_crate: self.root_crate.clone(),
            crate_by_name: self.crate_by_name.clone(),
            by_name: Default::default(),
            local_defs: Default::default(),
            local_defs_bloom: [0u64; 8],
            exports: Default::default(),
            pending: vec![],
            derive_pending: vec![],
            scr: ExpandScratch::default(),
            mod_resolver: None,
            scanned: self.scanned,
            linked: vec![],
            unlinked: vec![],
            n_loaded: self.n_loaded,
            mod_root: Default::default(),
            lexer: None,
            lexer1: None,
            derive_lexer: std::sync::Mutex::new(None),
            pm: None,
            attr_rule_names: Default::default(),
            derive_rule_names: Default::default(),
            attr_names_scanned: self.attr_names_scanned,
            attr_uses_rev: self.attr_uses_rev,
            attr_scan_floor: self.attr_scan_floor,
            attr_pending: vec![],
            builtin_item_helpers: Default::default(),
            attr_value_pending: vec![],
            generic_assert: self.generic_assert.clone(),
            lanes: vec![],
            body_worker_arenas: vec![],
            bg_drops: BgDrops::default(),
            item_epoch: 1,
            quiescent_epoch: 0,
            odd_attrs: Default::default(),
            loc_cache: Default::default(),
            final_world: false,
        }
    }

    /// The crate a node belongs to (the crate of the root of its ancestor chain).
    pub fn crate_of(&self, mut n: u32) -> u16 {
        loop {
            let p = self.arena.parent[n as usize];
            if p == NONE {
                return self.root_crate.get(&n).copied().unwrap_or(0);
            }
            n = p;
        }
    }

    /// The crate id of a crate root `FILE` node, if `root` is one.
    #[inline]
    pub fn root_crate_of(&self, root: u32) -> Option<u16> {
        self.root_crate.get(&root).copied()
    }

    pub fn sym_text(&self, s: u32) -> String {
        let b = self.syms.text(&self.src, s);
        match std::str::from_utf8(b) {
            Ok(t) => t.to_owned(),
            Err(_) => String::from_utf8_lossy(b).into_owned(),
        }
    }

    /// Token range of the content of the `ATTR` node `a`: inside `#[` .. `]`.
    pub fn attr_content(&self, a: usize) -> (usize, usize) {
        let inner = self.arena.flags(a) & 1 != 0;
        (self.arena.tok_lo[a] as usize + if inner { 3 } else { 2 }, self.arena.tok_hi[a] as usize - 1)
    }

    pub fn node_has_attr(&self, n: usize, name: u32) -> bool {
        self.arena
            .children(n)
            .take_while(|&c| self.arena.kind(c) == k::ATTR)
            .any(|c| self.arena.payload[c] == name)
    }

    #[inline]
    pub(super) fn local_defs_get(&self, krate: u16, name: u32) -> Option<&Vec<u32>> {
        let (bw, bm) = local_def_bloom_bit(krate, name);
        if (self.local_defs_bloom[bw] & bm) == 0 {
            return None;
        }
        self.local_defs.get(&(krate, name))
    }
}

#[inline]
pub(super) fn local_def_bloom_bit(krate: u16, name: u32) -> (usize, u64) {
    let h = ((krate as u32).wrapping_mul(0x9E37_79B1) ^ name).wrapping_mul(0x85EB_CA6B);
    let bit = (h >> 23) & 511;
    ((bit >> 6) as usize, 1u64 << (bit & 63))
}
