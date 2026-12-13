//! What a compiler under test needs to know to build one test case.

use crate::case::TestCase;
use crate::directives;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxKind {
    Lib,
    ProcMacro,
    Bin,
}

/// An auxiliary crate the test needs (`aux-build`, `aux-crate`, `proc-macro`, `aux-bin`).
#[derive(Clone, Debug)]
pub struct AuxSpec {
    pub source: PathBuf,
    pub kind: AuxKind,
    /// `--extern` name (`aux-crate: name=file.rs`; for `proc-macro` the crate name from the file stem).
    pub extern_name: Option<String>,
    /// `--extern` modifiers such as `noprelude`.
    pub modifiers: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// `path` or `path#revision`.
    pub id: String,
    pub mode: String,
    pub edition: Option<String>,
    pub revision: Option<String>,
    /// All revisions of the test file (for the automatic `--check-cfg`).
    pub revisions: Vec<String>,
    /// The test sets `no-auto-check-cfg`.
    pub no_auto_check_cfg: bool,
    /// The test has `add-minicore`: `tests/auxiliary/minicore.rs` is built and passed as `--extern minicore`.
    pub add_minicore: bool,
    /// The test has `incremental`: rustc gets `-C incremental=<out_dir>/inc`.
    pub incremental: bool,
    pub minicore_flags: Vec<String>,
    /// The test's `compile-flags`, verbatim.
    pub compile_flags: Vec<String>,
    pub rustc_env: Vec<(String, String)>,
    pub unset_rustc_env: Vec<String>,
    pub run_flags: Vec<String>,
    pub exec_env: Vec<(String, String)>,
    pub unset_exec_env: Vec<String>,
    pub failure_status: Option<i64>,
    /// Corpus root; the working directory for compiling (paths in diagnostics are relative to it).
    pub root: PathBuf,
    /// Test path relative to `root`.
    pub rel_path: String,
    /// Empty scratch directory unique to this case; a compiler under test should write its output here.
    pub out_dir: PathBuf,
    pub aux: Vec<AuxSpec>,
    /// Test needs a real aux build (not supported by the plain `rustc_compile` helper if `aux-bin` is present).
    pub unsupported: Option<String>,
}

impl Options {
    pub fn from_case(case: &TestCase, root: &Path, out_dir: &Path) -> Options {
        let dir = Path::new(&case.path).parent().unwrap_or(Path::new("")).join("auxiliary");
        let aux_path = |name: &str| root.join(&dir).join(name.trim());
        let mut aux = vec![];
        let mut unsupported = None;
        for a in &case.aux_build {
            aux.push(AuxSpec { source: aux_path(a), kind: AuxKind::Lib, extern_name: None, modifiers: None });
        }
        for a in &case.aux_crate {
            let (mods, rest) = match a.split_once(':') {
                Some((m, r)) if !m.contains('=') => (Some(m.to_string()), r),
                _ => (None, a.as_str()),
            };
            let (name, file) = rest.split_once('=').unwrap_or((rest, rest));
            aux.push(AuxSpec {
                source: aux_path(file),
                kind: AuxKind::Lib,
                extern_name: Some(name.trim().to_string()),
                modifiers: mods,
            });
        }
        for p in &case.proc_macro {
            let (mods, file) = match p.split_once(':') {
                Some((m, r)) => (Some(m.to_string()), r),
                None => (None, p.as_str()),
            };
            let stem = Path::new(file.trim()).file_stem().map(|s| s.to_string_lossy().replace('-', "_"));
            aux.push(AuxSpec { source: aux_path(file), kind: AuxKind::ProcMacro, extern_name: stem, modifiers: mods });
        }
        for b in &case.aux_bin {
            aux.push(AuxSpec { source: aux_path(b), kind: AuxKind::Bin, extern_name: None, modifiers: None });
            unsupported = Some("aux-bin".to_string());
        }
        Options {
            id: case.id(),
            mode: case.mode.clone(),
            edition: case.edition.clone(),
            revision: case.revision.clone(),
            revisions: case.revisions.clone(),
            no_auto_check_cfg: case.has_tag("no-auto-check-cfg"),
            add_minicore: case.has_tag("add-minicore"),
            incremental: case.has_tag("incremental"),
            minicore_flags: case.minicore_flags.clone(),
            compile_flags: case.compile_flags.clone(),
            rustc_env: case.rustc_env.clone(),
            unset_rustc_env: case.unset_rustc_env.clone(),
            run_flags: case.run_flags.clone(),
            exec_env: case.exec_env.clone(),
            unset_exec_env: case.unset_exec_env.clone(),
            failure_status: case.failure_status,
            root: root.to_path_buf(),
            rel_path: case.path.clone(),
            out_dir: out_dir.to_path_buf(),
            aux,
            unsupported,
        }
    }

    /// rustc-style arguments in compiletest order: `--edition`, `--cfg <revision>`, `--check-cfg`, `-L native=<dir>`
    /// (for `librust_test_helpers`), then the test's flags.
    /// Aux crates are not included (see [`crate::rustc::build_aux`]).
    pub fn rustc_args(&self) -> Vec<String> {
        let mut args = vec![];
        if let Some(e) = &self.edition {
            args.push(format!("--edition={e}"));
        }
        if let Some(r) = self.cfg_revision() {
            args.push("--cfg".to_string());
            args.push(r);
        }
        if !self.no_auto_check_cfg {
            let mut check = String::from("cfg(test,FALSE");
            for r in &self.revisions {
                check.push(',');
                check.push_str(&normalize_revision(r));
            }
            check.push(')');
            args.push("--check-cfg".to_string());
            args.push(check);
        }
        if let Some(dir) = crate::native::helpers_dir() {
            args.push("-L".to_string());
            args.push(format!("native={}", dir.display()));
        }
        args.extend(self.compile_flags.iter().map(|f| self.substitute(f)));
        args
    }

    /// compiletest placeholders in flags: `{{src-base}}`, `{{build-base}}`, `{{cwd}}`, `{{target}}`.
    pub fn substitute(&self, flag: &str) -> String {
        if !flag.contains("{{") {
            return flag.to_string();
        }
        flag.replace("{{src-base}}", &self.root.join("tests/ui").display().to_string())
            .replace("{{build-base}}", &self.out_dir.display().to_string())
            .replace("{{cwd}}", &self.root.display().to_string())
            .replace("{{target}}", "aarch64-apple-darwin")
    }

    /// The `--cfg` name of this revision (compiletest lowercases it and turns `-` into `_`).
    pub fn cfg_revision(&self) -> Option<String> {
        self.revision.as_deref().map(normalize_revision)
    }

    pub fn is_run(&self) -> bool {
        self.mode.starts_with("run-")
    }

    pub fn expects_compile_ok(&self) -> bool {
        self.mode.ends_with("-pass") || self.is_run()
    }
}

/// `aux-build` etc. of an auxiliary file's own header (aux crates may depend on other aux crates).
pub fn aux_deps_of(aux_src: &str, revision: Option<&str>) -> (Vec<String>, Vec<String>, bool) {
    let mut builds = vec![];
    let mut procs = vec![];
    let mut no_prefer_dynamic = false;
    for d in directives::scan(aux_src).iter().filter(|d| d.applies_to(revision)) {
        match d.name.as_str() {
            "aux-build" => builds.push(d.value_trimmed().to_string()),
            "proc-macro" => procs.push(d.value_trimmed().to_string()),
            "no-prefer-dynamic" => no_prefer_dynamic = true,
            _ => {}
        }
    }
    (builds, procs, no_prefer_dynamic)
}

pub fn normalize_revision(r: &str) -> String {
    r.to_lowercase().replace('-', "_")
}
