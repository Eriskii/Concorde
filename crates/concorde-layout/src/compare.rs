//! Comparison of our layout text with the oracle's, by field group, with a summary for reports.

use crate::fed::Rec;
use std::collections::BTreeMap;

/// The field groups compared, in report order.
pub const GROUPS: [&str; 9] = ["size", "align", "abi", "uninhabited", "offsets", "niche", "variants", "tag", "enc"];

/// Names of the groups where `ours` differs from the oracle's record (`vl*` count under `variants`).
pub fn differ(ours: &[(String, String)], theirs: &Rec) -> Vec<&'static str> {
    let get = |k: &str| ours.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str()).unwrap_or("-");
    let mut bad = Vec::new();
    let groups: [(&'static str, &[&str]); 8] = [
        ("size", &["size"]),
        ("align", &["align"]),
        ("abi", &["abi", "prims"]),
        ("uninhabited", &["uninhabited"]),
        ("offsets", &["fields"]),
        ("niche", &["niche"]),
        ("tag", &["tag"]),
        ("enc", &["enc"]),
    ];
    let differs = |keys: &[&str]| keys.iter().any(|k| get(k) != theirs.get(k));
    for (g, keys) in &groups[..6] {
        if differs(keys) {
            bad.push(*g);
        }
    }
    let vl_ours = ours.iter().filter(|(k, _)| k.starts_with("vl")).count();
    let vl_theirs = theirs.fields.keys().filter(|k| k.starts_with("vl")).count();
    let vl_differs =
        vl_ours != vl_theirs || ours.iter().filter(|(k, _)| k.starts_with("vl")).any(|(k, v)| theirs.get(k) != v);
    if get("variants") != theirs.get("variants") || vl_differs {
        bad.push("variants");
    }
    for (g, keys) in &groups[6..] {
        if differs(keys) {
            bad.push(*g);
        }
    }
    bad
}

/// Agreement counts per group and examples of mismatches by category.
#[derive(Default)]
pub struct Report {
    pub total: usize,
    pub exact: usize,
    pub per_group: BTreeMap<&'static str, usize>,
    /// category (kind of type, group) -> (count, first examples)
    pub mismatches: BTreeMap<(String, &'static str), (usize, Vec<String>)>,
    /// reason -> (count, examples) for types we could not compute
    pub blocked: BTreeMap<String, (usize, Vec<String>)>,
}

impl Report {
    pub fn ok(&mut self, key: &str, ours: &[(String, String)], theirs: &Rec) {
        self.total += 1;
        let bad = differ(ours, theirs);
        if bad.is_empty() {
            self.exact += 1;
        }
        let kind = type_kind(key, theirs);
        for g in &bad {
            *self.per_group.entry(g).or_default() += 1;
            let e = self.mismatches.entry((kind.clone(), g)).or_default();
            e.0 += 1;
            if e.1.len() < 3 {
                e.1.push(key.to_string());
            }
        }
    }

    pub fn blocked(&mut self, key: &str, why: &str) {
        let e = self.blocked.entry(why.chars().take(60).collect()).or_default();
        e.0 += 1;
        if e.1.len() < 2 {
            e.1.push(key.to_string());
        }
    }

    pub fn print(&self, title: &str) {
        let n_blocked: usize = self.blocked.values().map(|b| b.0).sum();
        println!(
            "== {title}: {} types: {} computed ({} exact), {} blocked",
            self.total + n_blocked,
            self.total,
            self.exact,
            n_blocked
        );
        for g in GROUPS {
            let bad = self.per_group.get(g).copied().unwrap_or(0);
            println!("   {g:<12} agree {:>6}/{:<6} mismatch {bad}", self.total - bad, self.total);
        }
        for ((kind, g), (n, ex)) in &self.mismatches {
            println!("   mismatch {kind:<14} {g:<12} {n:>5}  e.g. {}", ex.join("  |  "));
        }
        for (why, (n, ex)) in &self.blocked {
            println!("   blocked {n:>5}  {why}  e.g. {}", ex.join("  |  "));
        }
    }
}

/// A coarse kind for grouping: the ADT kind, or the head of the type text.
pub fn type_kind(key: &str, rec: &Rec) -> String {
    match rec.get("adt") {
        "-" => {}
        a => return a.to_string(),
    }
    if key.starts_with("{closure") {
        "closure".into()
    } else if key.starts_with('(') {
        "tuple".into()
    } else if key.starts_with('[') {
        "array/slice".into()
    } else if key.starts_with('&') || key.starts_with('*') {
        "pointer".into()
    } else if key.starts_with("fn") || key.starts_with("unsafe") || key.starts_with("extern") {
        "fn-ptr".into()
    } else {
        "other".into()
    }
}
