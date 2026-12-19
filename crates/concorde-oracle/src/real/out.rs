//! Record sinks. A record is one line: `tag TAB key TAB name=value TAB name=value ...`.

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;

/// Collects the lines of one dump; written sorted (bytewise) so output is independent of traversal order.
#[derive(Default)]
pub struct Sink {
    lines: Vec<String>,
}

/// Escapes a value so it fits in a tab-separated field on one line.
pub fn esc(s: &str) -> String {
    if !s.contains(['\t', '\n', '\r', '\\']) {
        return s.to_string();
    }
    let mut o = String::with_capacity(s.len() + 4);
    for c in s.chars() {
        match c {
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\\' => o.push_str("\\\\"),
            c => o.push(c),
        }
    }
    o
}

impl Sink {
    fn rec_any<K: AsRef<str>, V: AsRef<str>>(&mut self, tag: &str, key: &str, fields: &[(K, V)]) {
        let mut l = String::with_capacity(64 + key.len());
        let _ = write!(l, "{tag}\t{}", esc(key));
        for (k, v) in fields {
            let (k, v) = (k.as_ref(), v.as_ref());
            let _ = write!(l, "\t{k}={}", if v.is_empty() { "-".to_string() } else { esc(v) });
        }
        self.lines.push(l);
    }

    /// Adds `tag\tkey\tname=value...`. Empty values print as `-`.
    pub fn rec(&mut self, tag: &str, key: &str, fields: &[(&str, &str)]) {
        self.rec_any(tag, key, fields);
    }

    pub fn rec_owned<K: AsRef<str>, V: AsRef<str>>(&mut self, tag: &str, key: &str, fields: &[(K, V)]) {
        self.rec_any(tag, key, fields);
    }

    pub fn finish(mut self) -> Vec<String> {
        self.lines.sort_unstable();
        self.lines
    }
}

/// Writes lines to `dir/<name>.txt` or, without a directory, to stdout under a `## name` header.
pub fn write_dump(dir: Option<&Path>, name: &str, lines: &[String]) -> std::io::Result<()> {
    let mut buf = std::io::BufWriter::with_capacity(1 << 20, Vec::new());
    for l in lines {
        buf.write_all(l.as_bytes())?;
        buf.write_all(b"\n")?;
    }
    let bytes = buf.into_inner().map_err(|e| e.into_error())?;
    match dir {
        Some(d) => {
            std::fs::create_dir_all(d)?;
            std::fs::write(d.join(format!("{name}.txt")), bytes)
        }
        None => {
            let mut so = std::io::stdout().lock();
            writeln!(so, "## {name}")?;
            so.write_all(&bytes)
        }
    }
}
