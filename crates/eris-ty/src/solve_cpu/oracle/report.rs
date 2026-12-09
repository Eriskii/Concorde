//! Counts and examples per category.

use std::collections::BTreeMap;

#[derive(Default)]
pub struct Report {
    pub total: BTreeMap<&'static str, usize>,
    pub exact: BTreeMap<&'static str, usize>,
    pub cats: BTreeMap<(&'static str, String), (usize, Vec<String>)>,
}

impl Report {
    pub fn ok(&mut self, tag: &'static str) {
        *self.total.entry(tag).or_default() += 1;
        *self.exact.entry(tag).or_default() += 1;
    }

    pub fn fail(&mut self, tag: &'static str, cat: impl Into<String>, example: impl FnOnce() -> String) {
        *self.total.entry(tag).or_default() += 1;
        let e = self.cats.entry((tag, cat.into())).or_default();
        e.0 += 1;
        if e.1.len() < 4 {
            e.1.push(example());
        }
    }

    pub fn exact_of(&self, tag: &str) -> usize {
        self.exact.get(tag).copied().unwrap_or(0)
    }

    pub fn total_of(&self, tag: &str) -> usize {
        self.total.get(tag).copied().unwrap_or(0)
    }

    pub fn print(&self) -> String {
        let mut s = String::new();
        for (tag, n) in &self.total {
            let ex = self.exact.get(tag).copied().unwrap_or(0);
            s += &format!("{tag}: {ex}/{n} exact ({:.1}%)\n", 100.0 * ex as f64 / (*n).max(1) as f64);
        }
        let mut cats: Vec<_> = self.cats.iter().collect();
        cats.sort_by(|a, b| a.0.0.cmp(b.0.0).then(b.1.0.cmp(&a.1.0)));
        for ((tag, cat), (n, ex)) in cats {
            s += &format!("  {tag} / {cat}: {n}\n");
            for e in ex {
                s += &format!("      {e}\n");
            }
        }
        s
    }
}
