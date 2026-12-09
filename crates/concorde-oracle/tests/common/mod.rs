//! Shared by the oracle's end-to-end tests: runs the binary on `tests/cases/<name>.rs` and splits the dump sections.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;

pub struct Run {
    pub sections: HashMap<String, Vec<String>>,
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

impl Run {
    pub fn lines(&self, section: &str) -> &[String] {
        self.sections.get(section).unwrap_or_else(|| panic!("no section {section}; stderr:\n{}", self.stderr))
    }

    /// The lines of `section` that start with `prefix` (tag, tab, key...).
    pub fn with_prefix(&self, section: &str, prefix: &str) -> Vec<&String> {
        self.lines(section).iter().filter(|l| l.starts_with(prefix)).collect()
    }

    /// The single line starting with `prefix`.
    pub fn one(&self, section: &str, prefix: &str) -> &str {
        let v = self.with_prefix(section, prefix);
        assert_eq!(v.len(), 1, "expected one `{prefix}` line in {section}, got {v:#?}");
        v[0]
    }

    pub fn has(&self, section: &str, needle: &str) -> bool {
        self.lines(section).iter().any(|l| l.contains(needle))
    }
}

pub fn manifest() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Runs the oracle on `tests/cases/<name>.rs` as a binary crate named `name`.
pub fn run(name: &str, flags: &[&str]) -> Run {
    let out = Command::new(env!("CARGO_BIN_EXE_concorde-oracle"))
        .current_dir(manifest())
        .env("RUST_BACKTRACE", "0")
        .args(flags)
        .args(["--edition=2024", "--crate-type=bin", "--crate-name", name])
        .arg(format!("tests/cases/{name}.rs"))
        .output()
        .expect("spawn concorde-oracle");
    let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");
    let mut sections: HashMap<String, Vec<String>> = HashMap::new();
    let mut cur = String::new();
    for l in stdout.lines() {
        if let Some(n) = l.strip_prefix("## ") {
            cur = n.to_string();
            sections.entry(cur.clone()).or_default();
        } else {
            sections.get_mut(&cur).expect("line before a section header").push(l.to_string());
        }
    }
    Run { sections, code: out.status.code().unwrap_or(-1), stdout, stderr: String::from_utf8_lossy(&out.stderr).into() }
}
