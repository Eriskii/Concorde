//! What the graph hands around: children, what a file found, and jobs.

use crate::found::Found;
use crate::output::*;
use crate::pending::PendKind;
use std::path::PathBuf;
use std::sync::Arc;

/// A file some other file asked for, resolved: which candidate exists and how big it is.
pub struct Child {
    pub crate_id: u16,
    pub kind: PendKind,
    pub module: u32,
    pub includer: u32,
    /// Module path of a module file (for the declarations inside it).
    pub mpath: Vec<String>,
    pub path: PathBuf,
    /// The `relative` marker of the candidate that exists (see `modpath`).
    pub rel: Option<String>,
    pub size: u32,
    /// Set instead of the above when no candidate exists: the message.
    pub missing: Option<String>,
}

/// An `include!`-family site and what it names.
pub struct IncludeChild {
    pub doc: bool,
    /// `include!`: a file of the including module.
    pub file: Option<Child>,
    /// `include_str!` / `include_bytes!`: the bytes, or a missing-file message.
    pub data: Option<Result<DataFile, String>>,
}

/// What lexing and walking one file found, handed to the graph.
pub struct FileFound {
    pub worker: u16,
    pub found: Found,
    /// A false inner `#![cfg]` removes the file: its module is cfg-false and nothing in it is discovered.
    pub dead: bool,
    /// For each module of `found.mods`: the file it loads, resolved.
    pub kids: Vec<Option<Child>>,
    pub includes: Vec<IncludeChild>,
}

/// A file to lex, parse and place.
pub struct Job {
    pub idx: u32,
    pub level: u16,
    pub pos: u32,
    pub crate_id: u16,
    pub module: u32,
    pub path: PathBuf,
    pub size: u32,
    pub offset: u32,
    /// Precomputed scheduling priority for [`super::queue::JobQueue`] (hub/large flag in bit 32, size in low 32).
    pub priority: u64,
    /// The directory state and module path declarations in the file are resolved with.
    pub st: Arc<FileState>,
}

/// Roots are children of no file: they get a level of their own.
pub struct Roots {
    pub children: Vec<Child>,
}
