//! Comparison of our `sigs` records with the oracle's: the oracle's text is first stripped of its regions (ours are
//! erased), then records are matched by `(tag, key)` and compared field by field.

use super::records::Rec;
use std::collections::{BTreeMap, HashMap};

/// A parsed record: tag, key, fields.
pub type Parsed = (String, String, Vec<(String, String)>);

type Fields = Vec<(String, String)>;

pub fn parse_records(text: &str) -> Vec<Parsed> {
    text.lines()
        .filter_map(|line| {
            let mut it = line.split('\t');
            let tag = it.next()?.to_string();
            let key = it.next()?.to_string();
            let fields = it.filter_map(|f| f.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
            Some((tag, key, fields))
        })
        .collect()
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Removes every lifetime and `for<'a>` binder from a value, with the separators around them. Returns `None` for a
/// clause that is only about regions (`T: 'a`, `'a: 'b`).
pub fn erase_regions(s: &str) -> Option<String> {
    let mut s = s.to_string();
    // Binders.
    while let Some(i) = s.find("for<") {
        let Some(j) = s[i..].find("> ") else { break };
        s.replace_range(i..i + j + 2, "");
    }
    loop {
        let b = s.as_bytes();
        let mut found = None;
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'\'' && (i == 0 || !is_ident(b[i - 1])) {
                let mut j = i + 1;
                if s[j..].starts_with("{error}") {
                    j += 7;
                } else {
                    while j < b.len() && is_ident(b[j]) {
                        j += 1;
                    }
                }
                if j > i + 1 && !(j < b.len() && b[j] == b'\'') {
                    found = Some((i, j));
                    break;
                }
            }
            i += 1;
        }
        let Some((st, en)) = found else { break };
        let (pre, post) = (&s[..st], &s[en..]);
        let range = if pre.ends_with('&') && post.starts_with(' ') {
            (st, en + 1)
        } else if pre.ends_with(" + ") {
            // `dyn Tr + 'a`: the bound goes with its `+`, whatever follows it.
            (st - 3, en)
        } else if post.starts_with(", ") {
            (st, en + 2)
        } else if pre.ends_with(", ") {
            (st - 2, en)
        } else if pre.ends_with('<') && post.starts_with('>') {
            (st - 1, en + 1)
        } else if pre.ends_with(": ") || pre.is_empty() {
            return None;
        } else {
            (st, en)
        };
        s.replace_range(range.0..range.1, "");
    }
    Some(s)
}

/// Oracle fields with regions erased; `None` when the record is region-only.
fn normalize(fields: &[(String, String)]) -> Option<Vec<(String, String)>> {
    let mut out = Vec::new();
    for (k, v) in fields {
        let mut nv = if v == "-" { String::new() } else { erase_regions(v)? };
        if k == "p" && (nv.ends_with(": ") || nv.ends_with(':')) {
            return None;
        }
        if nv.is_empty() {
            nv = "-".into();
        }
        out.push((k.clone(), nv));
    }
    Some(out)
}

/// Per record kind: how our records fared.
#[derive(Default, Clone, Debug)]
pub struct TagStats {
    pub ours: usize,
    /// Ours whose key the oracle has (the item exists without expansion on both sides).
    pub joined: usize,
    pub exact: usize,
    /// Mismatches caused by a construct not lowered yet (the printed record has `{unsupported:..}`).
    pub unsupported: usize,
    pub wrong: usize,
    /// Mismatches whose record has a real `{error}` (a path whose target is macro-made, so unresolved).
    pub unresolved: usize,
    pub missing_in_oracle: usize,
    pub oracle_total: usize,
    pub oracle_only: usize,
}

#[derive(Default, Debug)]
pub struct Agreement {
    pub by_tag: BTreeMap<String, TagStats>,
    /// `tag.field -> (count, samples)` of mismatching fields.
    pub wrong_fields: BTreeMap<String, (usize, Vec<String>)>,
    /// `tag.reason -> count` of unsupported constructs.
    pub unsupported_by: BTreeMap<String, usize>,
    /// Oracle-only records by kind of cause.
    pub oracle_only_by: BTreeMap<String, usize>,
    /// Samples of records with an `{error}` (a path to something macro-made, or a lowering bug).
    pub unresolved_samples: BTreeMap<String, Vec<String>>,
}

impl Agreement {
    pub fn report(&self) -> String {
        let mut s =
            String::from("tag            ours  joined   exact  unsupp unresol   wrong  oracle-only  (oracle total)\n");
        for (t, st) in &self.by_tag {
            s.push_str(&format!(
                "{t:<12} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>12}  ({})\n",
                st.ours, st.joined, st.exact, st.unsupported, st.unresolved, st.wrong, st.oracle_only, st.oracle_total
            ));
        }
        s.push_str("mismatching fields:\n");
        for (k, (n, samples)) in &self.wrong_fields {
            s.push_str(&format!("  {k}: {n}\n"));
            for x in samples {
                s.push_str(&format!("      {x}\n"));
            }
        }
        s.push_str("unsupported constructs:\n");
        for (k, n) in &self.unsupported_by {
            s.push_str(&format!("  {k}: {n}\n"));
        }
        s.push_str("unresolved samples:\n");
        for (k, v) in &self.unresolved_samples {
            for x in v {
                s.push_str(&format!("  {k}: {x}\n"));
            }
        }
        s.push_str("oracle-only records:\n");
        for (k, n) in &self.oracle_only_by {
            s.push_str(&format!("  {k}: {n}\n"));
        }
        s
    }

    pub fn exact(&self, tag: &str) -> usize {
        self.by_tag.get(tag).map(|t| t.exact).unwrap_or(0)
    }
}

/// Compares `ours` with the oracle's records. `classify_oracle_only(tag, key)` says why an oracle record has no
/// counterpart of ours (macro-made, inside a body, ...).
pub fn compare(
    ours: &[Rec],
    oracle: &[Parsed],
    classify_oracle_only: &dyn Fn(&str, &str) -> String,
    samples: usize,
) -> Agreement {
    let mut ag = Agreement::default();
    let mut want: HashMap<(&str, &str), Vec<Fields>> = HashMap::new();
    for (tag, key, fields) in oracle {
        ag.by_tag.entry(tag.clone()).or_default().oracle_total += 1;
        if let Some(f) = normalize(fields) {
            want.entry((tag, key)).or_default().push(f);
        }
    }
    // Records are compared as multisets per `(tag, key)`.
    let mut groups: BTreeMap<(&str, &str), Vec<&Rec>> = BTreeMap::new();
    for r in ours {
        groups.entry((r.tag, r.key.as_str())).or_default().push(r);
    }
    for ((tag, key), recs) in &groups {
        let st = ag.by_tag.entry(tag.to_string()).or_default();
        st.ours += recs.len();
        let Some(cands) = want.get(&(*tag, *key)) else {
            st.missing_in_oracle += recs.len();
            continue;
        };
        st.joined += recs.len();
        let mut free: Vec<Option<&Vec<(String, String)>>> = cands.iter().map(Some).collect();
        let mut left: Vec<(&Rec, Vec<(String, String)>)> = Vec::new();
        for r in recs {
            let mine: Vec<(String, String)> = r
                .fields
                .iter()
                .map(|(k, v)| (k.to_string(), if v.is_empty() { "-".into() } else { v.clone() }))
                .collect();
            match free.iter_mut().find(|c| c.is_some_and(|c| *c == mine)) {
                Some(slot) => {
                    *slot = None;
                    st.exact += 1;
                }
                None => left.push((r, mine)),
            }
        }
        let mut rest = free.into_iter().flatten();
        for (r, mine) in left {
            let line = r.line();
            if line.contains("{unsupported:") {
                st.unsupported += 1;
                let mut s = line.as_str();
                while let Some(i) = s.find("{unsupported:") {
                    let name = s[i + 13..].split('}').next().unwrap_or("?");
                    *ag.unsupported_by.entry(format!("{}.{}", r.tag, name)).or_insert(0) += 1;
                    s = &s[i + 13..];
                }
                rest.next();
                continue;
            }
            if line.contains("{error}") || line.contains("{const-error}") {
                st.unresolved += 1;
                let e = ag.unresolved_samples.entry(r.tag.to_string()).or_default();
                if e.len() < samples {
                    e.push(line.chars().take(260).collect());
                }
                rest.next();
                continue;
            }
            st.wrong += 1;
            let cand = rest.next();
            match cand {
                Some(cand) => {
                    for ((k, a), (_, b)) in mine.iter().zip(cand.iter()) {
                        if a != b {
                            let e = ag.wrong_fields.entry(format!("{}.{}", r.tag, k)).or_default();
                            e.0 += 1;
                            if e.1.len() < samples {
                                e.1.push(format!("{}: ours `{a}` oracle `{b}`", r.key));
                            }
                        }
                    }
                }
                None => {
                    let e = ag.wrong_fields.entry(format!("{}.(extra record)", r.tag)).or_default();
                    e.0 += 1;
                    if e.1.len() < samples {
                        e.1.push(format!("{}: ours `{}` oracle none", r.key, line));
                    }
                }
            }
        }
    }
    let ours_keys: std::collections::HashSet<(&str, &str)> = ours.iter().map(|r| (r.tag, r.key.as_str())).collect();
    for (tag, key, _) in oracle {
        if !ours_keys.contains(&(tag.as_str(), key.as_str())) {
            ag.by_tag.entry(tag.clone()).or_default().oracle_only += 1;
            *ag.oracle_only_by.entry(format!("{tag}: {}", classify_oracle_only(tag, key))).or_insert(0) += 1;
        }
    }
    ag
}
