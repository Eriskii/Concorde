//! Differential results and the `report` printer (pass/fail by mode, failure kind and test category).

use crate::json::Json;
use crate::paths;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const PASS: &str = "pass";
/// The reference rustc did not behave as the header says; the case is excluded from pass rates.
pub const ORACLE_FAIL: &str = "oracle-fail";

#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub id: String,
    pub mode: String,
    /// Directory under `tests/ui` (e.g. `borrowck`), or `(root)`.
    pub category: String,
    /// `pass`, `oracle-fail`, or a failure kind (`compile-error`, `accepted-invalid`, `status-mismatch`,
    /// `stdout-mismatch`, `stderr-mismatch`, `timeout`, `no-executable`).
    pub kind: String,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub entries: Vec<Entry>,
    pub wall_secs: f64,
}

pub fn category_of(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').collect();
    match parts.as_slice() {
        ["tests", "ui", cat, _, ..] => cat.to_string(),
        _ => "(root)".to_string(),
    }
}

impl Report {
    /// Entries that count towards pass rates (the oracle agreed with the header).
    pub fn counted(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(|e| e.kind != ORACLE_FAIL)
    }

    pub fn total(&self) -> usize {
        self.counted().count()
    }

    pub fn passed(&self) -> usize {
        self.counted().filter(|e| e.kind == PASS).count()
    }

    pub fn failures(&self) -> impl Iterator<Item = &Entry> {
        self.counted().filter(|e| e.kind != PASS)
    }

    pub fn excluded(&self) -> usize {
        self.entries.len() - self.total()
    }

    pub fn pass_rate(&self) -> f64 {
        if self.total() == 0 { 0.0 } else { self.passed() as f64 * 100.0 / self.total() as f64 }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let mut text = String::new();
        for e in &self.entries {
            Json::obj(vec![
                ("id", Json::str(&e.id)),
                ("mode", Json::str(&e.mode)),
                ("category", Json::str(&e.category)),
                ("kind", Json::str(&e.kind)),
                ("detail", Json::str(&e.detail)),
            ])
            .write(&mut text);
            text.push('\n');
        }
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Report, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut entries = vec![];
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let j = Json::parse(line)?;
            entries.push(Entry {
                id: j.str_field("id").ok_or("missing id")?,
                mode: j.str_field("mode").unwrap_or_default(),
                category: j.str_field("category").unwrap_or_default(),
                kind: j.str_field("kind").ok_or("missing kind")?,
                detail: j.str_field("detail").unwrap_or_default(),
            });
        }
        Ok(Report { entries, wall_secs: 0.0 })
    }

    fn table(&self, title: &str, key: impl Fn(&Entry) -> String, limit: usize) -> String {
        let mut rows: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for e in self.counted() {
            let r = rows.entry(key(e)).or_default();
            r.0 += 1;
            r.1 += (e.kind == PASS) as usize;
        }
        let mut rows: Vec<_> = rows.into_iter().collect();
        rows.sort_by(|a, b| (b.1.0 - b.1.1).cmp(&(a.1.0 - a.1.1)).then(a.0.cmp(&b.0)));
        let mut out = format!("\n{title:<28} {:>7} {:>7} {:>7} {:>7}\n", "total", "pass", "fail", "pass%");
        for (name, (total, pass)) in rows.iter().take(limit) {
            let pct = *pass as f64 * 100.0 / *total as f64;
            out.push_str(&format!("{name:<28} {total:>7} {pass:>7} {:>7} {pct:>6.1}%\n", total - pass));
        }
        if rows.len() > limit {
            out.push_str(&format!("... {} more rows (use --all)\n", rows.len() - limit));
        }
        out
    }

    /// Pass/fail by mode, by failure kind and by test category (worst categories first).
    pub fn render(&self, limit: usize) -> String {
        let mut out = format!(
            "{} of {} pass ({:.2}%); {} excluded because rustc itself did not meet the header (oracle-fail)\n",
            self.passed(),
            self.total(),
            self.pass_rate(),
            self.excluded()
        );
        out.push_str(&self.table("by mode", |e| e.mode.clone(), limit));
        out.push_str(&self.table("by category", |e| e.category.clone(), limit));
        let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
        for e in self.failures() {
            *kinds.entry(e.kind.as_str()).or_default() += 1;
        }
        if !kinds.is_empty() {
            out.push_str("\nfailures by kind\n");
            for (k, n) in kinds {
                out.push_str(&format!("  {n:>6}  {k}\n"));
            }
        }
        out
    }

    pub fn print(&self, limit: usize) {
        print!("{}", self.render(limit));
    }
}

pub fn results_path(name: &str) -> PathBuf {
    paths::results_dir().join(format!("{name}.jsonl"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(id: &str, kind: &str) -> Entry {
        Entry {
            id: id.into(),
            mode: "run-pass".into(),
            category: category_of(id),
            kind: kind.into(),
            detail: String::new(),
        }
    }

    #[test]
    fn counts_and_roundtrip() {
        let r = Report {
            entries: vec![
                e("tests/ui/a/x.rs", PASS),
                e("tests/ui/a/y.rs", "timeout"),
                e("tests/ui/b/z.rs", PASS),
                e("tests/ui/b/w.rs", ORACLE_FAIL),
            ],
            wall_secs: 0.0,
        };
        assert_eq!((r.total(), r.passed(), r.excluded()), (3, 2, 1));
        let p = std::env::temp_dir().join(format!("concorde-testkit-report-{}.jsonl", std::process::id()));
        r.save(&p).unwrap();
        assert_eq!(Report::load(&p).unwrap().entries, r.entries);
        let _ = fs::remove_file(p);
        assert!(r.render(10).contains("by category"));
    }
}
