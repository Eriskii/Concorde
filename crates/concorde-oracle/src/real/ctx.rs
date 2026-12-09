//! Shared state for all dumps.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use rustc_middle::ty::TyCtxt;

use crate::cli::Opts;

pub struct Cx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub opts: Opts,
    /// File name prefixes to strip, longest first.
    pub strip: Vec<String>,
    /// `SourceFile::start_pos` -> display name.
    pub(super) files: RefCell<HashMap<u32, Rc<str>>>,
}

impl<'tcx> Cx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>, opts: &Opts) -> Self {
        let mut strip = opts.strip.clone();
        if let Ok(cwd) = std::env::current_dir() {
            strip.push(format!("{}/", cwd.display()));
        }
        strip.push(format!("{}/lib/rustlib/src/rust/", sysroot()));
        strip.push(format!("{}/lib/rustlib/rustc-src/rust/", sysroot()));
        strip.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Cx { tcx, opts: opts.clone(), strip, files: RefCell::default() }
    }

    /// Whether a record with this def path passes `--oracle-filter`.
    pub fn keep(&self, def_path: &str) -> bool {
        self.opts.filter.is_empty() || self.opts.filter.iter().any(|p| def_path.starts_with(p.as_str()))
    }
}

/// The sysroot rustc runs with (embedded at build time).
pub fn sysroot() -> &'static str {
    option_env!("CONCORDE_ORACLE_SYSROOT").unwrap_or("")
}
