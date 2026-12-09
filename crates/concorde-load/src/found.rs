//! What discovery finds in one level: module declarations with the files they may live in, the selected branches
//! of `cfg_if!` / `cfg_select!`, and `include!`-family sites.

use std::path::PathBuf;

/// Where the parent of a module declaration is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parent {
    /// A module that already has a row (global id).
    Module(u32),
    /// An inline module found earlier in the same file (index into that file's `Found::mods`).
    Local(u32),
}

/// `RawMod::decl_node` / `Branch::call_node` of a declaration found on tokens in the item list of a file (not inside a
/// macro branch): it has an arena node, which is filled in once the file is parsed.
pub const PENDING_NODE: u32 = u32::MAX - 1;

/// Module flags (`ModuleRow::flags`).
pub mod mflag {
    /// `mod x { .. }`: its items are in the declaring file.
    pub const INLINE: u8 = 1;
    /// Recorded but not read (see `graph::LAZY_MODULES`); loadable with `Loaded::load_lazy`.
    pub const LAZY: u8 = 2;
    /// Its `#[cfg]` is false: not read, its contents do not exist.
    pub const CFG_FALSE: u8 = 4;
    /// Declared inside a `cfg_if!` / `cfg_select!` branch, so there is no `MOD` node in the arena.
    pub const IN_MACRO: u8 = 8;
    /// Its file has been read (file modules) or its items are in the arena (inline modules).
    pub const LOADED: u8 = 16;
}

/// One `mod` declaration, in discovery order.
#[derive(Clone, Debug)]
pub struct RawMod {
    pub parent: Parent,
    pub name: String,
    /// Batch-local symbol id of the name.
    pub name_local: u32,
    /// Batch-local arena index of the `MOD` node (`NONE` inside macro branches).
    pub decl_node: u32,
    /// Batch-local index of the `mod` keyword token.
    pub decl_tok: u32,
    pub flags: u8,
    /// Module path from the crate root, including this module.
    pub path: Vec<String>,
    /// Candidate files with the `relative` marker each gives the module (empty for inline and cfg-false modules).
    pub cands: Vec<(PathBuf, Option<String>)>,
}

/// A `cfg_if!` / `cfg_select!` call and the branch it selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Branch {
    /// Batch-local arena index of the `MACRO_CALL`, or `NONE` for a call found inside another branch.
    pub call_node: u32,
    /// Batch-local token range of the selected branch's contents (inside its braces); empty when no branch holds.
    pub lo: u32,
    pub hi: u32,
}

/// An `include!`, `include_str!` or `include_bytes!` site with a literal path.
#[derive(Clone, Debug)]
pub struct IncludeSite {
    pub kind: IncludeKind,
    /// Batch-local token index of the macro name.
    pub tok: u32,
    pub path: PathBuf,
    /// `#[doc = include_str!(..)]`: documentation text, skipped unless asked for.
    pub doc: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncludeKind {
    /// `include!`: Rust items or an expression, lexed and parsed like a module file.
    Rust,
    /// `include_str!` / `include_bytes!`: raw bytes, not lexed.
    Data,
}

/// Everything found in one file.
#[derive(Default, Debug)]
pub struct Found {
    pub mods: Vec<RawMod>,
    pub branches: Vec<Branch>,
    pub cfg_errors: u32,
}
