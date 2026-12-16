//! Well-known identifiers of one lexed batch, found by one pass over its symbol table.
//!
//! The lexer pre-seeds only keywords, so `cfg`, `path`, `include!`, `doc` and friends have batch-local ids. One scan
//! of `sym_lo`/`sym_hi` (a symbol per cache line at worst, about 30 us for a big level) finds them all, and builds a
//! per-symbol table of the attribute names that are inert after parsing.

use crate::toks::NONE;

macro_rules! names {
    ($($id:ident = $text:expr),* $(,)?) => {
        /// Index of a well-known name in [`Known::ids`].
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub enum K { $($id),* }
        const NAMES: &[&str] = &[$($text),*];
    };
}

names! {
    Cfg = "cfg", CfgAttr = "cfg_attr", Path = "path", Include = "include", IncludeStr = "include_str",
    IncludeBytes = "include_bytes", CfgIf = "cfg_if", CfgSelect = "cfg_select", Doc = "doc",
    Test = "test", Bench = "bench", Core = "core", Std = "std",
}

/// Attribute names (first path segment) that carry no meaning for compilation once the item is kept: docs,
/// stability, lints and diagnostics, and the tool namespaces. Conservative: `rustc_*` attributes that change
/// semantics (`rustc_builtin_macro`, `rustc_layout_scalar_valid_range_*`, `rustc_intrinsic`, ...) are not listed.
pub const INERT: &[&str] = &[
    "doc",
    "stable",
    "unstable",
    "rustc_const_stable",
    "rustc_const_unstable",
    "rustc_const_stable_indirect",
    "rustc_diagnostic_item",
    "rustc_confusables",
    "rustc_on_unimplemented",
    "rustc_deprecated",
    "deprecated",
    "allow",
    "warn",
    "deny",
    "forbid",
    "expect",
    "must_use",
    "rustfmt",
    "clippy",
    "rustdoc",
    "automatically_derived",
    "unstable_feature_bound",
];

/// Local ids of the well-known names (`NONE` when the batch never mentions one), and a flag per local symbol id
/// telling whether it names an inert attribute.
pub struct Known {
    pub ids: [u32; NAMES.len()],
    pub inert: Vec<u8>,
    /// Subtracted from a symbol id to index `inert` (0 for a batch; `LOCAL_TAG` for the streaming loader's tagged
    /// worker-local ids).
    tag: u32,
}

/// The names the streaming loader reserves in every worker's symbol table (see `SymTab::init_reserved`), in order:
/// the well-known names, then the inert attribute names that are not among them. Their local ids are fixed, so no
/// scan is needed.
pub fn reserved_names() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = NAMES.to_vec();
    v.extend(INERT.iter().filter(|n| !NAMES.contains(n)));
    // Names the lexer pre-seeds have global ids already.
    v.retain(|n| !concorde_lex::sym::PRESEEDED.contains(n));
    v
}

impl Known {
    pub fn id(&self, k: K) -> u32 {
        self.ids[k as usize]
    }

    /// The well-known ids of tables initialized with [`reserved_names`]: worker-local ids, tagged.
    pub fn reserved() -> Known {
        use concorde_lex::cpu::stream::LOCAL_TAG;
        use concorde_lex::sym::FIRST_DYNAMIC;
        let names = reserved_names();
        let tagged = |i: usize| (FIRST_DYNAMIC + i as u32) | LOCAL_TAG;
        let mut ids = [NONE; NAMES.len()];
        for (k, id) in ids.iter_mut().enumerate() {
            *id = match concorde_lex::sym::PRESEEDED.iter().position(|p| *p == NAMES[k]) {
                Some(p) => p as u32,
                None => tagged(names.iter().position(|n| *n == NAMES[k]).expect("reserved")),
            };
        }
        let mut inert = vec![0u8; FIRST_DYNAMIC as usize + names.len()];
        for (i, p) in concorde_lex::sym::PRESEEDED.iter().enumerate() {
            inert[i] = INERT.contains(p) as u8;
        }
        for (i, name) in names.iter().enumerate() {
            inert[FIRST_DYNAMIC as usize + i] = INERT.contains(name) as u8;
        }
        Known { ids, inert, tag: LOCAL_TAG }
    }

    /// Scans symbols `0..n_syms` whose text is `src[sym_lo[i]..sym_hi[i]]` (`sym_lo == NONE`: pre-seeded and absent).
    pub fn scan(src: &[u8], sym_lo: &[u32], sym_hi: &[u32]) -> Known {
        let mut ids = [NONE; NAMES.len()];
        let mut inert = vec![0u8; sym_lo.len()];
        let longest = NAMES.iter().chain(INERT).map(|n| n.len()).max().unwrap_or(0);
        for (i, (&lo, &hi)) in sym_lo.iter().zip(sym_hi).enumerate() {
            if lo == NONE {
                continue;
            }
            let len = (hi - lo) as usize;
            if len > longest || len < 3 {
                continue;
            }
            let text = &src[lo as usize..hi as usize];
            if let Some(k) = NAMES.iter().position(|n| n.as_bytes() == text) {
                ids[k] = i as u32;
            }
            if INERT.iter().any(|n| n.as_bytes() == text) {
                inert[i] = 1;
            }
        }
        Known { ids, inert, tag: 0 }
    }

    /// Whether local symbol `s` names an inert attribute.
    #[inline]
    pub fn is_inert(&self, s: u32) -> bool {
        // Pre-seeded ids are global and untagged.
        let i = if s < concorde_lex::sym::FIRST_DYNAMIC { s } else { s.wrapping_sub(self.tag) };
        self.inert.get(i as usize).is_some_and(|&b| b != 0)
    }
}
