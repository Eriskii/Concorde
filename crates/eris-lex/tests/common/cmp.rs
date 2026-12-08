//! Token-by-token comparison of the GPU's canonical tokens against an oracle's, with categorized disagreements.

use std::collections::BTreeMap;

use super::canon::CTok;

#[derive(Default)]
pub struct Cat {
    pub count: u64,
    pub examples: Vec<String>,
}

#[derive(Default)]
pub struct Report {
    pub oracle_tokens: u64,
    pub agree: u64,
    pub files: u64,
    pub files_exact: u64,
    pub cats: BTreeMap<String, Cat>,
}

impl Report {
    pub fn miss(&mut self, cat: String, example: impl FnOnce() -> String) {
        let c = self.cats.entry(cat).or_default();
        c.count += 1;
        if c.examples.len() < 3 {
            c.examples.push(example());
        }
    }

    pub fn merge(&mut self, o: Report) {
        self.oracle_tokens += o.oracle_tokens;
        self.agree += o.agree;
        self.files += o.files;
        self.files_exact += o.files_exact;
        for (k, v) in o.cats {
            let c = self.cats.entry(k).or_default();
            c.count += v.count;
            for e in v.examples {
                if c.examples.len() < 3 {
                    c.examples.push(e);
                }
            }
        }
    }

    pub fn disagreements(&self) -> u64 {
        self.cats.values().map(|c| c.count).sum()
    }

    pub fn print(&self, title: &str) {
        println!("== {title}");
        println!(
            "files compared: {}  files with exact token agreement: {}  oracle tokens: {}  tokens agreeing: {}",
            self.files, self.files_exact, self.oracle_tokens, self.agree
        );
        if self.cats.is_empty() {
            println!("no disagreements");
        }
        for (k, c) in &self.cats {
            println!("  [{}] {}", c.count, k);
            for e in &c.examples {
                println!("      {e}");
            }
        }
    }
}

fn snippet(src: &str, lo: usize, hi: usize) -> String {
    let hi = hi.min(src.len()).max(lo.min(src.len()));
    let lo = lo.min(src.len());
    let s = String::from_utf8_lossy(&src.as_bytes()[lo..hi]).into_owned();
    let s: String = s.chars().take(40).collect();
    s.replace('\n', "\\n")
}

fn detail_diff(m: &CTok, o: &CTok) -> Option<String> {
    if m.kind != o.kind {
        return Some(format!("kind: mine={:?} oracle={:?}", m.kind, o.kind));
    }
    if m.flags != o.flags {
        return Some(format!("flags of {:?}: mine={:#06b} oracle={:#06b}", m.kind, m.flags, o.flags));
    }
    if m.name != o.name {
        return Some(format!("name/suffix of {:?}: mine={:?} oracle={:?}", m.kind, m.name, o.name));
    }
    if m.err != o.err {
        return Some(format!("error code: mine={} oracle={}", m.err, o.err));
    }
    if m.punct != o.punct {
        return Some(format!("punct char: mine={} oracle={}", m.punct as char, o.punct as char));
    }
    if m.joint != o.joint {
        return Some(format!("JOINT: mine={} oracle={}", m.joint, o.joint));
    }
    None
}

/// Compares file `label` (source `src`). Returns true if every token agreed and the counts match.
pub fn compare(label: &str, src: &str, mine: &[CTok], oracle: &[CTok], rep: &mut Report) -> bool {
    rep.files += 1;
    rep.oracle_tokens += oracle.len() as u64;
    let (mut i, mut j) = (0, 0);
    let mut exact = mine.len() == oracle.len();
    while i < mine.len() && j < oracle.len() {
        let (m, o) = (&mine[i], &oracle[j]);
        if m.lo == o.lo && m.hi == o.hi {
            match detail_diff(m, o) {
                None => rep.agree += 1,
                Some(cat) => {
                    exact = false;
                    rep.miss(cat, || format!("{label}:{} `{}`", m.lo, snippet(src, m.lo, m.hi)));
                }
            }
            i += 1;
            j += 1;
        } else {
            exact = false;
            rep.miss(format!("span: mine {:?} vs oracle {:?}", m.kind, o.kind), || {
                format!(
                    "{label}:{} mine `{}` ({}..{}) oracle `{}` ({}..{})",
                    m.lo,
                    snippet(src, m.lo, m.hi),
                    m.lo,
                    m.hi,
                    snippet(src, o.lo, o.hi),
                    o.lo,
                    o.hi
                )
            });
            if m.lo < o.lo {
                i += 1;
            } else if o.lo < m.lo {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    for m in &mine[i..] {
        exact = false;
        rep.miss(format!("extra GPU token {:?}", m.kind), || {
            format!("{label}:{} `{}`", m.lo, snippet(src, m.lo, m.hi))
        });
    }
    for o in &oracle[j..] {
        exact = false;
        rep.miss(format!("missing GPU token (oracle {:?})", o.kind), || {
            format!("{label}:{} `{}`", o.lo, snippet(src, o.lo, o.hi))
        });
    }
    if exact {
        rep.files_exact += 1;
    }
    exact
}
