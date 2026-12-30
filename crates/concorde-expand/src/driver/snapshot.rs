//! Snapshot inspection/reconstruction and incremental crate-extension helpers for [`Expander`].

use super::*;
use crate::expand::ExpandScratch;
use concorde_cpu::{FxMap, FxSet};

/// Borrowed view of `Expander`'s private fields for zero-copy serialization in `concorde-front::snapshot`.
pub struct ExpanderPrivateRef<'a> {
    pub last_format: Option<u32>,
    pub defer_stack: &'a [u32],
    pub materialized: &'a FxMap<u32, (u32, u32)>,
    pub body_pending: &'a [u32],
    pub by_name: &'a FxMap<u32, Vec<u32>>,
    pub local_defs: &'a FxMap<(u16, u32), Vec<u32>>,
    pub exports: &'a FxMap<(u16, u32), u32>,
    pub pending: &'a [u32],
    pub derive_pending: &'a [u32],
    pub scanned: usize,
    pub linked: &'a [u32],
    pub unlinked: &'a [u32],
    pub n_loaded: usize,
    pub attr_rule_names: &'a FxSet<u32>,
    pub derive_rule_names: &'a FxSet<u32>,
    pub attr_names_scanned: usize,
    pub attr_pending: &'a [u32],
    pub item_epoch: u64,
    pub quiescent_epoch: u64,
}

/// Owned payload needed to reconstruct an [`Expander`] from a binary snapshot.
pub struct ExpanderSnapshotParts {
    pub toks: Toks,
    pub src: Source,
    pub syms: Symbols,
    pub arena: Arena,
    pub dead: Vec<u8>,
    pub hyg: Hygiene,
    pub prog: Program,
    pub macros: Vec<MacroInfo>,
    pub crates: Vec<CrateInfo>,
    pub names: Names,
    pub expansions: Vec<Exp>,
    pub exp_of: FxMap<u32, u32>,
    pub diags: Vec<Diag>,
    pub syntax_errors: Vec<SyntaxError>,
    pub formats: Vec<crate::builtins::FormatArgs>,
    pub last_format: Option<u32>,
    pub inline_asms: Vec<crate::builtins::asm::InlineAsm>,
    pub opts: ExpandOptions,
    pub deferred: Vec<Deferred>,
    pub defer_stack: Vec<u32>,
    pub materialized: FxMap<u32, (u32, u32)>,
    pub body_root: FxMap<u32, u32>,
    pub body_pending: Vec<u32>,
    pub files: Vec<FileMeta>,
    pub user_root: Option<(std::path::PathBuf, String)>,
    pub lib_roots: Vec<(std::path::PathBuf, String)>,
    pub env_sealed: Vec<u16>,
    pub by_name: FxMap<u32, Vec<u32>>,
    pub local_defs: FxMap<(u16, u32), Vec<u32>>,
    pub exports: FxMap<(u16, u32), u32>,
    pub pending: Vec<u32>,
    pub derive_pending: Vec<u32>,
    pub scanned: usize,
    pub linked: Vec<u32>,
    pub unlinked: Vec<u32>,
    pub n_loaded: usize,
    pub mod_root: FxMap<u32, u32>,
    pub attr_rule_names: FxSet<u32>,
    pub derive_rule_names: FxSet<u32>,
    pub attr_names_scanned: usize,
    pub attr_pending: Vec<u32>,
    pub item_epoch: u64,
    pub quiescent_epoch: u64,
    /// `Expander::saved_uses`.
    pub uses: super::scope::SavedUses,
}

impl Expander {
    /// Borrows all private expander tables for binary prefix-snapshot serialization.
    pub fn private_state(&self) -> ExpanderPrivateRef<'_> {
        ExpanderPrivateRef {
            last_format: self.last_format,
            defer_stack: &self.defer_stack,
            materialized: &self.materialized,
            body_pending: &self.body_pending,
            by_name: &self.by_name,
            local_defs: &self.local_defs,
            exports: &self.exports,
            pending: &self.pending,
            derive_pending: &self.derive_pending,
            scanned: self.scanned,
            linked: &self.linked,
            unlinked: &self.unlinked,
            n_loaded: self.n_loaded,
            attr_rule_names: &self.attr_rule_names,
            derive_rule_names: &self.derive_rule_names,
            attr_names_scanned: self.attr_names_scanned,
            attr_pending: &self.attr_pending,
            item_epoch: self.item_epoch,
            quiescent_epoch: self.quiescent_epoch,
        }
    }

    /// Reconstructs an [`Expander`] from deserialized snapshot parts.
    pub fn from_snapshot_parts(p: ExpanderSnapshotParts) -> Expander {
        let root_crate = p.crates.iter().enumerate().map(|(i, c)| (c.root, i as u16)).collect();
        let mut crate_by_name = FxMap::with_capacity_and_hasher(p.crates.len(), Default::default());
        for (i, c) in p.crates.iter().enumerate() {
            crate_by_name.entry(c.name.clone()).or_insert(i as u16);
        }
        let mut local_defs_bloom = [0u64; 8];
        for &(cr, name) in p.local_defs.keys() {
            let (bw, bm) = super::local_def_bloom_bit(cr, name);
            local_defs_bloom[bw] |= bm;
        }
        let mut body_attr_exps = FxSet::default();
        let n_arena = p.arena.len();
        for &node in p.exp_of.keys() {
            if (node as usize) < n_arena && crate::arena::is_non_macro_stmt_or_expr(p.arena.kind(node as usize)) {
                body_attr_exps.insert(node);
            }
        }
        let mut ex = Expander {
            toks: p.toks,
            src: p.src,
            syms: p.syms,
            arena: p.arena,
            dead: p.dead,
            hyg: p.hyg,
            prog: p.prog,
            macros: p.macros,
            crates: p.crates,
            names: p.names,
            expansions: p.expansions,
            exp_of: p.exp_of,
            body_attr_exps,
            diags: p.diags,
            syntax_errors: p.syntax_errors,
            stats: vec![],
            formats: p.formats,
            last_format: p.last_format,
            inline_asms: p.inline_asms,
            opts: p.opts,
            pool: concorde_cpu::shared_pool(),
            last: LastExpand::default(),
            deferred: p.deferred,
            defer_stack: p.defer_stack,
            materialized: p.materialized,
            body_root: p.body_root,
            body_pending: p.body_pending,
            files: p.files,
            user_root: p.user_root,
            lib_roots: p.lib_roots,
            env_sealed: p.env_sealed,
            renames: Default::default(),
            resolve_cache: Default::default(),
            root_crate,
            crate_by_name,
            by_name: p.by_name,
            local_defs: p.local_defs,
            local_defs_bloom,
            exports: p.exports,
            pending: p.pending,
            derive_pending: p.derive_pending,
            scr: ExpandScratch::default(),
            mod_resolver: None,
            scanned: p.scanned,
            linked: p.linked,
            unlinked: p.unlinked,
            n_loaded: p.n_loaded,
            mod_root: p.mod_root,
            lexer: None,
            lexer1: None,
            derive_lexer: std::sync::Mutex::new(None),
            pm: None,
            attr_rule_names: p.attr_rule_names,
            derive_rule_names: p.derive_rule_names,
            attr_names_scanned: p.attr_names_scanned,
            attr_uses_rev: 0,
            attr_scan_floor: 0,
            attr_pending: p.attr_pending,
            builtin_item_helpers: Default::default(),
            attr_value_pending: vec![],
            generic_assert: Default::default(),
            lanes: vec![],
            body_worker_arenas: vec![],
            bg_drops: BgDrops::default(),
            item_epoch: p.item_epoch,
            quiescent_epoch: p.quiescent_epoch,
            odd_attrs: Default::default(),
            loc_cache: Default::default(),
            final_world: false,
        };
        ex.restore_uses(p.uses);
        ex
    }

    /// Appends a newly loaded downstream crate on top of an already-expanded prefix.
    pub fn push_crate(&mut self, info: CrateInfo) -> u16 {
        let id = self.crates.len() as u16;
        self.root_crate.insert(info.root, id);
        self.crate_by_name.entry(info.name.clone()).or_insert(id);
        self.crates.push(info);
        self.generic_assert = std::sync::OnceLock::new();
        self.bump_item_epoch();
        id
    }

    /// Updates the loaded-node boundary after appending newly loaded crate nodes from a snapshot extension.
    pub fn set_n_loaded(&mut self, n: usize) {
        self.n_loaded = n;
    }

    /// Applies `#[cfg]` to and scans only the crate roots in `range`, queuing their macros/calls/derives/mods.
    pub fn start_crates(&mut self, range: std::ops::Range<usize>) {
        let roots: Vec<(usize, usize)> = self.crates[range]
            .iter()
            .map(|c| (c.root as usize, self.arena.end(c.root as usize)))
            .collect();
        if !roots.is_empty() {
            self.kill_scan(roots);
            self.bump_item_epoch();
        }
    }

    /// Ensures the symbol interning index is populated over the current `src`.
    pub fn prepare_syms(&mut self) {
        self.syms.prepare(&self.src);
    }
}
