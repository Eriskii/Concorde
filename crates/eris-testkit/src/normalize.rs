//! Output normalization so run results compare across processes: scratch paths and thread ids differ per run.

use std::path::Path;

/// Replace the scratch directory with `$OUT`, strip the corpus root, and mask thread ids in panic messages
/// (`thread 'main' (12345) panicked` -> `thread 'main' (TID) panicked`).
pub fn normalize(s: &str, out_dir: &Path, root: &Path) -> String {
    let s = s.replace(&out_dir.display().to_string(), "$OUT").replace(&format!("{}/", root.display()), "");
    mask_timings(&mask_thread_ids(&s))
}

/// libtest prints `finished in 0.01s`; mask the number.
fn mask_timings(s: &str) -> String {
    const PREFIX: &str = "finished in ";
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find(PREFIX) {
        let after = pos + PREFIX.len();
        out.push_str(&rest[..after]);
        rest = &rest[after..];
        let n = rest.bytes().take_while(|b| b.is_ascii_digit() || *b == b'.').count();
        if n > 0 && rest[n..].starts_with('s') {
            out.push('T');
            rest = &rest[n..];
        }
    }
    out.push_str(rest);
    out
}

fn mask_thread_ids(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find("thread '") {
        let after = pos + "thread '".len();
        out.push_str(&rest[..after]);
        rest = &rest[after..];
        // thread name, then `' (digits)`
        let Some(close) = rest.find('\'') else { break };
        let name_len = close + 1;
        let tail = &rest[name_len..];
        if let Some(num) = tail.strip_prefix(" (") {
            let digits = num.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && num[digits..].starts_with(')') {
                out.push_str(&rest[..name_len]);
                out.push_str(" (TID");
                rest = &num[digits..];
                continue;
            }
        }
        out.push_str(&rest[..name_len]);
        rest = tail;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_ids_and_paths() {
        let s = "thread 'main' (123) panicked at x.rs:1:1\nthread '<unnamed>' (7) panicked\nthread 'a' b\n/w/out/exe /root/tests/a.rs\nfinished in 0.01s; finished in 12.5s";
        let n = normalize(s, Path::new("/w/out"), Path::new("/root"));
        assert_eq!(
            n,
            "thread 'main' (TID) panicked at x.rs:1:1\nthread '<unnamed>' (TID) panicked\nthread 'a' b\n$OUT/exe tests/a.rs\nfinished in Ts; finished in Ts"
        );
    }
}
