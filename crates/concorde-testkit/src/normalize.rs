//! Output normalization so run results compare across processes: scratch paths and thread ids differ per run.

use std::path::Path;

/// Replace the scratch directory with `$OUT`, strip the corpus root, mask thread ids in panic messages
/// (`thread 'main' (12345) panicked` -> `thread 'main' (TID) panicked`) and the directory of the standard library's
/// sources (`mask_std_src`).
pub fn normalize(s: &str, out_dir: &Path, root: &Path) -> String {
    let s = s.replace(&out_dir.display().to_string(), "$OUT").replace(&format!("{}/", root.display()), "");
    mask_std_src(&mask_timings(&mask_thread_ids(&s)))
}

/// The standard library's source directory in a path is `$STD/` (`$STD/core/src/iter/range.rs:548:1`). rustc names a
/// std span by its remapped path (`/rustc/<commit hash>/library/`) or, when the `rust-src` component is installed, by
/// that copy (`<sysroot>/lib/rustlib/src/rust/library/`), depending on whether the code was generated in std's own
/// build or in the program's (a generic instance): which one a panic location shows depends on the machine and on
/// rustc's partition of code between crates, not on the program, so it is masked like thread ids.
fn mask_std_src(s: &str) -> String {
    const SRC: &str = "/lib/rustlib/src/rust/library/";
    const REMAP: &str = "/rustc/";
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    loop {
        let src = rest.find(SRC).map(|i| (i, i + SRC.len()));
        // `/rustc/` followed by a 40-digit hex commit hash and `/library/`.
        let remap = rest.match_indices(REMAP).find_map(|(i, _)| {
            let h = &rest[i + REMAP.len()..];
            let n = h.bytes().take_while(u8::is_ascii_hexdigit).count();
            (n == 40 && h[n..].starts_with("/library/")).then(|| (i, i + REMAP.len() + n + "/library/".len()))
        });
        let Some((start, end)) = [src, remap].into_iter().flatten().min_by_key(|m| m.0) else { break };
        // The sysroot copy's path starts after the last space, quote or line start before the marker.
        let from = if rest[start..].starts_with(SRC) {
            rest[..start].rfind(|c: char| c.is_whitespace() || c == '"' || c == '\'').map_or(0, |j| j + 1)
        } else {
            start
        };
        out.push_str(&rest[..from]);
        out.push_str("$STD/");
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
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
        let r = "at /rustc/58cf8f9c35b355199727627d07ae34a4e2846d67/library/core/src/a.rs:1:1:\n\
                 at /Users/u/.rustup/toolchains/x/lib/rustlib/src/rust/library/core/src/a.rs:1:1:\n/rustc/12/library/";
        assert_eq!(
            normalize(r, Path::new("/w/out"), Path::new("/root")),
            "at $STD/core/src/a.rs:1:1:\nat $STD/core/src/a.rs:1:1:\n/rustc/12/library/"
        );
    }
}
