//! One indexed test case: a test file plus one revision (or none), with its resolved headers.

use crate::cond;
use crate::directives::{self, Annotation, Directive};
use crate::hash::sha256_hex;
use crate::json::Json;

pub const MODES: &[&str] =
    &["check-pass", "build-pass", "run-pass", "check-fail", "build-fail", "run-fail", "run-crash", "run-fail-or-crash"];

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TestCase {
    /// Path relative to the corpus root, e.g. `tests/ui/foo/bar.rs`.
    pub path: String,
    pub revision: Option<String>,
    /// All revisions declared by the test file (this case is one of them, or none are declared).
    pub revisions: Vec<String>,
    /// Pass/fail mode; `check-fail` when the test has none (the ui default).
    pub mode: String,
    pub explicit_mode: bool,
    pub edition: Option<String>,
    pub compile_flags: Vec<String>,
    pub run_flags: Vec<String>,
    /// `minicore-compile-flags` (used when the test has `add-minicore`).
    pub minicore_flags: Vec<String>,
    pub rustc_env: Vec<(String, String)>,
    pub exec_env: Vec<(String, String)>,
    pub unset_rustc_env: Vec<String>,
    pub unset_exec_env: Vec<String>,
    pub aux_build: Vec<String>,
    pub aux_bin: Vec<String>,
    /// Raw `aux-crate` values (`[modifiers:]name=file.rs`).
    pub aux_crate: Vec<String>,
    pub proc_macro: Vec<String>,
    pub known_bug: bool,
    pub failure_status: Option<i64>,
    pub error_patterns: Vec<String>,
    pub annotations: Vec<Annotation>,
    /// Raw `ignore-*`/`only-*`/`needs-*`/`*-llvm-*` directives that apply to this revision.
    pub conditions: Vec<String>,
    /// Why this case is not applicable on macOS aarch64 (first matching directive name); None when applicable.
    pub skip: Option<String>,
    /// Other directive names seen (valueless flags like `no-prefer-dynamic`, `run-rustfix`, ...).
    pub tags: Vec<String>,
    /// SHA-256 of the file contents.
    pub sha: String,
    pub non_utf8: bool,
}

impl TestCase {
    pub fn id(&self) -> String {
        match &self.revision {
            Some(r) => format!("{}#{r}", self.path),
            None => self.path.clone(),
        }
    }

    pub fn has_aux(&self) -> bool {
        !(self.aux_build.is_empty()
            && self.aux_bin.is_empty()
            && self.aux_crate.is_empty()
            && self.proc_macro.is_empty())
    }

    pub fn applicable(&self) -> bool {
        self.skip.is_none()
    }

    pub fn is_run(&self) -> bool {
        self.mode.starts_with("run-")
    }

    pub fn expects_pass(&self) -> bool {
        self.mode.ends_with("-pass")
    }

    pub fn has_tag(&self, t: &str) -> bool {
        self.tags.iter().any(|x| x == t)
    }

    pub fn to_json(&self) -> Json {
        let pairs =
            |v: &[(String, String)]| Json::Arr(v.iter().map(|(k, v)| Json::strs(&[k.as_str(), v.as_str()])).collect());
        let ann = Json::Arr(
            self.annotations
                .iter()
                .map(|a| Json::Arr(vec![Json::Int(a.line as i64), Json::str(&a.kind), Json::str(&a.msg)]))
                .collect(),
        );
        Json::obj(vec![
            ("path", Json::str(&self.path)),
            ("revision", Json::opt_str(&self.revision)),
            ("revisions", Json::strs(&self.revisions)),
            ("mode", Json::str(&self.mode)),
            ("explicit_mode", Json::Bool(self.explicit_mode)),
            ("edition", Json::opt_str(&self.edition)),
            ("compile_flags", Json::strs(&self.compile_flags)),
            ("run_flags", Json::strs(&self.run_flags)),
            ("minicore_flags", Json::strs(&self.minicore_flags)),
            ("rustc_env", pairs(&self.rustc_env)),
            ("exec_env", pairs(&self.exec_env)),
            ("unset_rustc_env", Json::strs(&self.unset_rustc_env)),
            ("unset_exec_env", Json::strs(&self.unset_exec_env)),
            ("aux_build", Json::strs(&self.aux_build)),
            ("aux_bin", Json::strs(&self.aux_bin)),
            ("aux_crate", Json::strs(&self.aux_crate)),
            ("proc_macro", Json::strs(&self.proc_macro)),
            ("known_bug", Json::Bool(self.known_bug)),
            ("failure_status", self.failure_status.map_or(Json::Null, Json::Int)),
            ("error_patterns", Json::strs(&self.error_patterns)),
            ("annotations", ann),
            ("conditions", Json::strs(&self.conditions)),
            ("skip", Json::opt_str(&self.skip)),
            ("tags", Json::strs(&self.tags)),
            ("sha", Json::str(&self.sha)),
            ("non_utf8", Json::Bool(self.non_utf8)),
        ])
    }

    pub fn from_json(j: &Json) -> Option<TestCase> {
        let pairs = |key: &str| -> Vec<(String, String)> {
            j.get(key)
                .map(|v| {
                    v.as_arr()
                        .iter()
                        .filter_map(|p| match p.as_arr() {
                            [k, v] => Some((k.as_str()?.to_string(), v.as_str()?.to_string())),
                            _ => None,
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let annotations = j
            .get("annotations")
            .map(|v| {
                v.as_arr()
                    .iter()
                    .filter_map(|a| match a.as_arr() {
                        [l, k, m] => Some(Annotation {
                            line: l.as_i64()? as usize,
                            kind: k.as_str()?.to_string(),
                            msg: m.as_str()?.to_string(),
                        }),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(TestCase {
            path: j.str_field("path")?,
            revision: j.str_field("revision"),
            revisions: j.strs_field("revisions"),
            mode: j.str_field("mode")?,
            explicit_mode: j.get("explicit_mode")?.as_bool()?,
            edition: j.str_field("edition"),
            compile_flags: j.strs_field("compile_flags"),
            run_flags: j.strs_field("run_flags"),
            minicore_flags: j.strs_field("minicore_flags"),
            rustc_env: pairs("rustc_env"),
            exec_env: pairs("exec_env"),
            unset_rustc_env: j.strs_field("unset_rustc_env"),
            unset_exec_env: j.strs_field("unset_exec_env"),
            aux_build: j.strs_field("aux_build"),
            aux_bin: j.strs_field("aux_bin"),
            aux_crate: j.strs_field("aux_crate"),
            proc_macro: j.strs_field("proc_macro"),
            known_bug: j.get("known_bug")?.as_bool()?,
            failure_status: j.get("failure_status").and_then(Json::as_i64),
            error_patterns: j.strs_field("error_patterns"),
            annotations,
            conditions: j.strs_field("conditions"),
            skip: j.str_field("skip"),
            tags: j.strs_field("tags"),
            sha: j.str_field("sha")?,
            non_utf8: j.get("non_utf8").and_then(Json::as_bool).unwrap_or(false),
        })
    }
}

/// Revisions declared by `//@ revisions: a b c` (declaration order).
pub fn revisions_of(directives: &[Directive]) -> Vec<String> {
    let mut revs = vec![];
    for d in directives.iter().filter(|d| d.name == "revisions" && d.revision.is_none()) {
        revs.extend(d.value_trimmed().split_whitespace().map(str::to_string));
    }
    revs
}

/// Directives evaluated for applicability rather than kept as tags.
fn is_condition_name(n: &str) -> bool {
    n.starts_with("ignore-")
        || n.starts_with("only-")
        || n.starts_with("needs-")
        || n.ends_with("-llvm-version")
        || n.ends_with("-llvm-major-version")
}

/// Resolve one revision of a test file into a case. `src_bytes` is the raw file.
pub fn build_case(path: &str, src_bytes: &[u8], directives: &[Directive], revision: Option<&str>) -> TestCase {
    let non_utf8 = std::str::from_utf8(src_bytes).is_err();
    let src = String::from_utf8_lossy(src_bytes);
    let mut c = TestCase {
        path: path.to_string(),
        revision: revision.map(str::to_string),
        revisions: revisions_of(directives),
        mode: "check-fail".to_string(),
        rustc_env: vec![("RUSTC_ICE".into(), "0".into()), ("RUST_BACKTRACE".into(), "short".into())],
        sha: sha256_hex(src_bytes),
        non_utf8,
        ..Default::default()
    };
    let llvm = crate::paths::llvm_version();
    for d in directives.iter().filter(|d| d.applies_to(revision)) {
        let n = d.name.as_str();
        let v = d.value_trimmed();
        match n {
            _ if MODES.contains(&n) => {
                c.mode = n.to_string();
                c.explicit_mode = true;
            }
            "compile-flags" => c.compile_flags.extend(directives::split_flags(v)),
            "run-flags" => c.run_flags.extend(directives::split_flags(v)),
            "minicore-compile-flags" => c.minicore_flags.extend(directives::split_flags(v)),
            "edition" => c.edition = Some(directives::edition_of(v)),
            "aux-build" => c.aux_build.push(v.to_string()),
            "aux-bin" => c.aux_bin.push(v.to_string()),
            "aux-crate" => c.aux_crate.push(v.to_string()),
            "proc-macro" => c.proc_macro.push(v.to_string()),
            "exec-env" => c.exec_env.push(directives::parse_env(d.value.as_deref().unwrap_or(""))),
            "rustc-env" => c.rustc_env.push(directives::parse_env(d.value.as_deref().unwrap_or(""))),
            "unset-exec-env" => c.unset_exec_env.push(v.to_string()),
            "unset-rustc-env" => c.unset_rustc_env.push(v.to_string()),
            "known-bug" => c.known_bug = true,
            "failure-status" => c.failure_status = v.parse().ok(),
            "error-pattern" => c.error_patterns.push(v.to_string()),
            "revisions" => {}
            _ if is_condition_name(n) => {
                c.conditions.push(match &d.value {
                    Some(val) => format!("{n}: {}", val.trim()),
                    None => n.to_string(),
                });
                if c.skip.is_none() {
                    c.skip = cond::skip_reason(d, llvm);
                }
            }
            _ => {
                if !c.tags.iter().any(|t| t == n) {
                    c.tags.push(n.to_string());
                }
            }
        }
    }
    c.annotations = directives::annotations(&src, revision);
    c
}
