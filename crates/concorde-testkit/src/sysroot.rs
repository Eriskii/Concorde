//! Crates the sysroot holds twice. The `rustc-dev` rustup component adds the compiler's own copies of crates that
//! std also ships (libc, getopts, ...), so `extern crate libc;` (via `feature(rustc_private)`) is ambiguous
//! (E0464). The rust-std component's manifest says which copy std itself links; tests that name such a crate with
//! `extern crate` get `--extern noprelude:<crate>=<its .rmeta>` (rustc links the sibling .rlib). Nothing in the toolchain directory is touched.

use crate::paths;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

/// crate name -> rlib that rust-std ships, for each crate name with more than one candidate in the libdir.
fn std_copies() -> &'static BTreeMap<String, PathBuf> {
    static M: OnceLock<BTreeMap<String, PathBuf>> = OnceLock::new();
    M.get_or_init(|| {
        let mut out = BTreeMap::new();
        let Ok(o) = Command::new(paths::rustc_path()).args(["--print", "target-libdir"]).output() else { return out };
        let libdir = PathBuf::from(String::from_utf8_lossy(&o.stdout).trim());
        // <sysroot>/lib/rustlib/<triple>/lib  ->  <sysroot>/lib/rustlib, <triple>
        let (Some(triple), Some(rustlib)) =
            (libdir.parent().and_then(|p| p.file_name()), libdir.parent().and_then(|p| p.parent()))
        else {
            return out;
        };
        let manifest = fs::read_to_string(rustlib.join(format!("manifest-rust-std-{}", triple.to_string_lossy())))
            .unwrap_or_default();
        // Candidate hashes per crate name, over every rlib/rmeta in the libdir.
        let mut hashes: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for e in fs::read_dir(&libdir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".rlib").or_else(|| name.strip_suffix(".rmeta")) else { continue };
            let Some((krate, hash)) = stem.strip_prefix("lib").and_then(|s| s.rsplit_once('-')) else { continue };
            let v = hashes.entry(krate.to_string()).or_default();
            if !v.contains(&hash.to_string()) {
                v.push(hash.to_string());
            }
        }
        for (krate, hs) in hashes.into_iter().filter(|(_, h)| h.len() > 1) {
            let shipped = hs.iter().find(|h| {
                let rlib = format!("/lib{krate}-{h}.rlib");
                manifest.lines().any(|l| l.ends_with(&rlib))
            });
            if let Some(h) = shipped {
                let rlib = libdir.join(format!("lib{krate}-{h}.rmeta"));
                if rlib.exists() && rlib.with_extension("rlib").exists() {
                    out.insert(krate, rlib);
                }
            }
        }
        out
    })
}

/// `--extern` arguments disambiguating the duplicated crates that `source` pulls in with `extern crate`.
pub fn extern_args(source: &str) -> Vec<String> {
    let mut args = vec![];
    for (krate, rlib) in std_copies() {
        let named = source.lines().any(|l| {
            let l = l.trim_start();
            let l = l.strip_prefix("pub ").unwrap_or(l);
            l.strip_prefix("extern crate ").is_some_and(|r| {
                let r = r.trim_start();
                r.strip_prefix(krate.as_str())
                    .is_some_and(|t| !t.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
            })
        });
        if named {
            if args.is_empty() {
                args.push("-Zunstable-options".to_string()); // `noprelude` needs it
            }
            args.push("--extern".to_string());
            args.push(format!("noprelude:{krate}={}", rlib.display()));
        }
    }
    args
}
