//! What glibc provides, known without a copy of it.
use std::sync::OnceLock;

/// The global symbols that programs can link with (those with a default version, as `readelf --dyn-syms` shows them with
/// `@@`) in `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` and the loader, sorted: of Debian's glibc 2.41 for x86-64 and
/// Ubuntu's 2.39 for ARM64 together. A newer glibc has more.
const NAMES: &str = include_str!("glibc.txt");
pub(super) const NEWEST: &str = "2.41";

/// Whether glibc or libgcc defines the symbol `name`.
pub(super) fn defines(name: &str) -> bool {
    static SORTED: OnceLock<Vec<&str>> = OnceLock::new();
    SORTED.get_or_init(|| NAMES.lines().collect()).binary_search(&name).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_names_are_sorted_and_complete_enough() {
        let names: Vec<&str> = NAMES.lines().collect();
        assert!(names.is_sorted() && names.len() > 3500);
        for n in
            ["malloc", "sinf", "_Unwind_Resume", "__stack_chk_guard", "__tls_get_addr", "environ", "__errno_location"]
        {
            assert!(defines(n), "{n}");
        }
        // (`atexit` is in a static part of glibc, which needs its files.)
        for n in ["adler32", "atexit", "", "GLIBC_2.17"] {
            assert!(!defines(n), "{n}");
        }
    }
}
