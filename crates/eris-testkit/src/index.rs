//! `index`: walk the corpus, parse headers, write/read the JSON-lines index, count categories.

use crate::case::{self, MODES, TestCase};
use crate::directives;
use crate::json::Json;
use crate::paths;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// All `.rs` test files under `tests/ui` (compiletest rules: skip `auxiliary/`, dot/`#`/`~` names).
pub fn collect_files(root: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    let mut stack = vec![root.join("tests/ui")];
    while let Some(dir) = stack.pop() {
        if dir.join("compiletest-ignore-dir").exists() {
            continue;
        }
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let path = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if name != "auxiliary" {
                    stack.push(path);
                }
            } else if ft.is_file() && path.extension().is_some_and(|x| x == "rs") && !name.starts_with(['.', '#', '~'])
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// Cases of one file: one per declared revision, or a single case.
pub fn cases_of_file(rel_path: &str, bytes: &[u8]) -> Vec<TestCase> {
    let src = String::from_utf8_lossy(bytes);
    let dirs = directives::scan(&src);
    let revs = case::revisions_of(&dirs);
    if revs.is_empty() {
        vec![case::build_case(rel_path, bytes, &dirs, None)]
    } else {
        revs.iter().map(|r| case::build_case(rel_path, bytes, &dirs, Some(r))).collect()
    }
}

pub fn build_index(root: &Path) -> Vec<TestCase> {
    let mut cases = vec![];
    for file in collect_files(root) {
        let Ok(bytes) = fs::read(&file) else { continue };
        let rel = file.strip_prefix(root).unwrap_or(&file).to_string_lossy().into_owned();
        cases.extend(cases_of_file(&rel, &bytes));
    }
    cases
}

pub fn write_index(path: &Path, cases: &[TestCase]) -> Result<(), String> {
    let mut text = String::new();
    for c in cases {
        c.to_json().write(&mut text);
        text.push('\n');
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))
}

pub fn read_index(path: &Path) -> Result<Vec<TestCase>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {} (run `index` first): {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| {
            let j = Json::parse(l).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
            TestCase::from_json(&j).ok_or_else(|| format!("{}:{}: malformed record", path.display(), i + 1))
        })
        .collect()
}

pub fn load_index() -> Result<Vec<TestCase>, String> {
    read_index(&paths::index_path())
}

/// The first real target set: applicable run-pass cases without aux crates.
pub fn first_target_set(cases: &[TestCase]) -> Vec<&TestCase> {
    cases.iter().filter(|c| c.mode == "run-pass" && c.applicable() && !c.has_aux() && !c.known_bug).collect()
}

pub struct Summary {
    pub files: usize,
    pub cases: usize,
    pub by_mode: BTreeMap<String, usize>,
    pub applicable_by_mode: BTreeMap<String, usize>,
    pub applicable_no_aux_by_mode: BTreeMap<String, usize>,
    pub skip_reasons: BTreeMap<String, usize>,
    pub known_bug: usize,
    pub with_revisions: usize,
    pub with_aux: usize,
    pub annotated_errors: usize,
    pub target_set: usize,
    pub target_set_plain: usize,
}

pub fn summarize(cases: &[TestCase]) -> Summary {
    let mut s = Summary {
        files: 0,
        cases: cases.len(),
        by_mode: BTreeMap::new(),
        applicable_by_mode: BTreeMap::new(),
        applicable_no_aux_by_mode: BTreeMap::new(),
        skip_reasons: BTreeMap::new(),
        known_bug: 0,
        with_revisions: 0,
        with_aux: 0,
        annotated_errors: 0,
        target_set: 0,
        target_set_plain: 0,
    };
    let mut seen = std::collections::HashSet::new();
    for m in MODES {
        s.by_mode.insert(m.to_string(), 0);
    }
    for c in cases {
        if seen.insert(&c.path) {
            s.files += 1;
        }
        *s.by_mode.entry(c.mode.clone()).or_default() += 1;
        if c.applicable() {
            *s.applicable_by_mode.entry(c.mode.clone()).or_default() += 1;
            if !c.has_aux() {
                *s.applicable_no_aux_by_mode.entry(c.mode.clone()).or_default() += 1;
            }
        } else if let Some(r) = &c.skip {
            *s.skip_reasons.entry(r.clone()).or_default() += 1;
        }
        s.known_bug += c.known_bug as usize;
        s.with_revisions += c.revision.is_some() as usize;
        s.with_aux += c.has_aux() as usize;
        s.annotated_errors += c.annotations.iter().filter(|a| a.kind == "ERROR").count();
    }
    let target = first_target_set(cases);
    s.target_set = target.len();
    s.target_set_plain = target.iter().filter(|c| c.compile_flags.is_empty()).count();
    s
}

pub fn print_summary(s: &Summary) {
    println!("{} test files, {} cases (file x revision)", s.files, s.cases);
    println!("\n{:<20} {:>7} {:>11} {:>14}", "mode", "total", "applicable", "applicable,no-aux");
    for (m, n) in &s.by_mode {
        let a = s.applicable_by_mode.get(m).copied().unwrap_or(0);
        let b = s.applicable_no_aux_by_mode.get(m).copied().unwrap_or(0);
        let explicit = if m == "check-fail" { " (incl. default)" } else { "" };
        println!("{m:<20} {n:>7} {a:>11} {b:>14}{explicit}");
    }
    println!("\nwith aux crates: {}, with revisions: {}, known-bug: {}", s.with_aux, s.with_revisions, s.known_bug);
    println!("//~ ERROR annotations: {}", s.annotated_errors);
    println!("\nFirst target set (run-pass, applicable on macOS aarch64, no aux, not known-bug): {}", s.target_set);
    println!("  of which with no compile-flags at all: {}", s.target_set_plain);
    let mut reasons: Vec<_> = s.skip_reasons.iter().collect();
    reasons.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    println!("\nNot applicable here, by first matching directive (top 15):");
    for (r, n) in reasons.iter().take(15) {
        println!("  {r:<36} {n}");
    }
}
