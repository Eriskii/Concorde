//! The loader against rustc itself. One `cargo build -Zbuild-std=std,panic_unwind --target aarch64-apple-darwin -v`
//! of a hello world (`RUSTC_BOOTSTRAP=1`, a fresh target directory, release profile) provides both oracles:
//!
//! - the rustc command lines, from which the hard-coded graph (`graph::STD_GRAPH`, `cfgset::TARGET_CFG`) is
//!   re-derived and compared, and
//! - the `--emit=dep-info` files, which list every file rustc read for each crate: the loader must read exactly
//!   those (with the documented exceptions for lazy modules and documentation includes).

mod support;

use concorde_load::cfgset::TARGET_CFG;
use concorde_load::graph::{STD_GRAPH, crate_id};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use support::{library, load, normalize, scratch};

struct Build {
    log: String,
    deps: PathBuf,
    build_dir: PathBuf,
}

fn build() -> &'static Build {
    static B: OnceLock<Build> = OnceLock::new();
    B.get_or_init(|| {
        let dir = scratch("rustc_oracle");
        std::fs::create_dir_all(dir.join("hello/src")).unwrap();
        std::fs::write(
            dir.join("hello/Cargo.toml"),
            "[package]\nname = \"hello\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        std::fs::write(dir.join("hello/src/main.rs"), "fn main() { println!(\"hello\"); }\n").unwrap();
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
        let out = Command::new(cargo)
            .current_dir(dir.join("hello"))
            .env("RUSTC_BOOTSTRAP", "1")
            .args(["build", "--release", "-Zbuild-std=std,panic_unwind", "--target", "aarch64-apple-darwin", "-v"])
            .arg("--target-dir")
            .arg(dir.join("tgt"))
            .output()
            .expect("cargo");
        let log = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "build-std failed:\n{log}");
        Build {
            log,
            deps: dir.join("tgt/aarch64-apple-darwin/release/deps"),
            build_dir: dir.join("tgt/aarch64-apple-darwin/release/build"),
        }
    })
}

/// Splits a command line like a shell (single and double quotes, no escapes).
fn shell_split(s: &str) -> Vec<String> {
    let (mut out, mut cur, mut quote, mut any) = (Vec::new(), String::new(), None, false);
    for c in s.chars() {
        match (c, quote) {
            ('\'' | '"', None) => {
                quote = Some(c);
                any = true;
            }
            (q, Some(open)) if q == open => quote = None,
            (c, None) if c.is_whitespace() => {
                if any || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            (c, _) => cur.push(c),
        }
    }
    if any || !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Registry sources (`~/.cargo/registry/src/index.crates.io-*/<crate>-<ver>/..`) are the same bytes as
/// `library/vendor/<crate>-<ver>/..`; this maps one onto the other so paths compare.
fn map_registry(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if let Some(i) = s.find("/registry/src/") {
        let rest = &s[i + "/registry/src/".len()..];
        let rest = rest.split_once('/').map_or(rest, |x| x.1);
        return library().join("vendor").join(rest);
    }
    p.to_path_buf()
}

struct RustcCrate {
    name: String,
    edition: String,
    root: PathBuf,
    cfgs: BTreeSet<String>,
    externs: BTreeMap<String, String>,
}

/// The library crates of the build (`--crate-type lib|rlib`), from the `Running `rustc ..`` lines.
fn rustc_crates() -> Vec<RustcCrate> {
    let mut out = Vec::new();
    for line in build().log.lines() {
        let Some(cmd) = line.trim().strip_prefix("Running `rustc ").and_then(|c| c.strip_suffix('`')) else { continue };
        let a = shell_split(cmd);
        let val = |flag: &str| a.iter().position(|x| x == flag).map(|i| a[i + 1].clone());
        if !matches!(val("--crate-type").as_deref(), Some("lib" | "rlib")) {
            continue;
        }
        let mut cfgs = BTreeSet::new();
        let mut externs = BTreeMap::new();
        for (i, x) in a.iter().enumerate() {
            if x == "--cfg" {
                cfgs.insert(a[i + 1].clone());
            } else if x == "--extern" {
                let (lhs, path) = a[i + 1].split_once('=').unwrap();
                let name = lhs.rsplit(':').next().unwrap().to_string();
                let file = Path::new(path).file_name().unwrap().to_string_lossy().into_owned();
                let krate = file.strip_prefix("lib").unwrap().rsplit_once('-').unwrap().0.to_string();
                externs.insert(name, krate);
            }
        }
        out.push(RustcCrate {
            name: val("--crate-name").unwrap(),
            edition: val("--edition")
                .map(|e| e.replace("--edition=", ""))
                .unwrap_or_else(|| a.iter().find_map(|x| x.strip_prefix("--edition=")).unwrap().to_string()),
            root: map_registry(Path::new(a.iter().find(|x| x.ends_with(".rs")).unwrap())),
            cfgs,
            externs,
        });
    }
    out
}

#[test]
fn graph_matches_cargo() {
    let found = rustc_crates();
    assert_eq!(
        found.len(),
        STD_GRAPH.len(),
        "crates cargo builds: {:?}",
        found.iter().map(|c| &c.name).collect::<Vec<_>>()
    );
    for rc in &found {
        let id = crate_id(&rc.name).unwrap_or_else(|| panic!("cargo builds {} which the graph lacks", rc.name));
        let spec = &STD_GRAPH[id as usize];
        assert_eq!(spec.edition.to_string(), rc.edition, "{}: edition", rc.name);
        assert_eq!(library().join(spec.root), rc.root, "{}: root", rc.name);
        let mut mine: BTreeSet<String> = spec.features.iter().map(|f| format!("feature=\"{f}\"")).collect();
        mine.extend(spec.cfgs.iter().map(|c| c.to_string()));
        assert_eq!(mine, rc.cfgs, "{}: --cfg flags", rc.name);
        let deps: BTreeMap<String, String> = spec.deps.iter().map(|(n, c)| (n.to_string(), c.to_string())).collect();
        assert_eq!(deps, rc.externs, "{}: --extern", rc.name);
    }
}

#[test]
fn build_script_outputs_match() {
    // The eight cfgs and STD_ENV_ARCH the four build scripts emit (the run outputs of cargo).
    let mut cfgs = BTreeSet::new();
    let mut env = BTreeSet::new();
    for e in std::fs::read_dir(&build().build_dir).unwrap() {
        let out = e.unwrap().path().join("output");
        let Ok(text) = std::fs::read_to_string(out) else { continue };
        for l in text.lines() {
            if let Some(c) = l.strip_prefix("cargo:rustc-cfg=") {
                cfgs.insert(c.to_string());
            }
            if let Some(c) = l.strip_prefix("cargo:rustc-env=") {
                env.insert(c.to_string());
            }
        }
    }
    let mine: BTreeSet<String> = STD_GRAPH.iter().flat_map(|c| c.cfgs.iter().map(|s| s.to_string())).collect();
    assert_eq!(mine, cfgs);
    assert_eq!(cfgs.len(), 8);
    let mine_env: BTreeSet<String> =
        STD_GRAPH.iter().flat_map(|c| c.env.iter().map(|(k, v)| format!("{k}={v}"))).collect();
    assert_eq!(mine_env, env);
}

#[test]
fn target_cfg_matches_rustc() {
    let out = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()))
        .env("RUSTC_BOOTSTRAP", "1")
        .args(["--print", "cfg", "--target", "aarch64-apple-darwin", "-C", "opt-level=3"])
        .output()
        .unwrap();
    let theirs: BTreeSet<String> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| match l.split_once('=') {
            Some((k, v)) => format!("{k}={}", v.trim_matches('"')),
            None => l.to_string(),
        })
        .collect();
    let mine: BTreeSet<String> = TARGET_CFG.iter().map(|s| s.to_string()).collect();
    assert_eq!(mine, theirs);
}

/// `.d` file entries: `out: dep dep ..` with spaces escaped as `\ `.
fn dep_info(file: &Path) -> Vec<PathBuf> {
    let text = std::fs::read_to_string(file).unwrap();
    let first = text.lines().next().unwrap();
    let deps = first.split_once(": ").unwrap().1;
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = deps.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&' ') => {
                cur.push(' ');
                chars.next();
            }
            ' ' => {
                if !cur.is_empty() {
                    out.push(PathBuf::from(std::mem::take(&mut cur)));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(PathBuf::from(cur));
    }
    out
}

/// Files rustc read, per crate name: `(.rs files, other files)`, normalized.
fn rustc_files() -> BTreeMap<String, (BTreeSet<PathBuf>, BTreeSet<PathBuf>)> {
    let mut by = BTreeMap::new();
    for e in std::fs::read_dir(&build().deps).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_none_or(|x| x != "d") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
        let name = stem.rsplit_once('-').unwrap().0.to_string();
        if name == "hello" {
            continue;
        }
        let (rs, other) = by.entry(name).or_insert_with(|| (BTreeSet::new(), BTreeSet::new()));
        for d in dep_info(&p) {
            let d = normalize(&map_registry(&d));
            if d.extension().is_some_and(|x| x == "rs") {
                rs.insert(d)
            } else {
                other.insert(d)
            };
        }
    }
    by
}

fn is_lazy_path(p: &Path) -> bool {
    let s = p.to_string_lossy();
    s.contains("/stdarch/") || s.contains("/portable-simd/crates/core_simd/")
}

fn check_file_sets(lazy: bool, proc_macro: bool) {
    let theirs = rustc_files();
    let ld = load(0, |o| {
        o.lazy = lazy;
        o.proc_macro = proc_macro;
        o.doc_includes = true;
    });
    assert!(ld.diags.is_empty(), "parse diagnostics: {:?}", ld.diags.iter().take(3).collect::<Vec<_>>());
    let mut mine: BTreeMap<String, BTreeSet<PathBuf>> = BTreeMap::new();
    for f in &ld.files {
        mine.entry(ld.crates[f.crate_id as usize].name.clone()).or_default().insert(normalize(&f.path));
    }
    let mut total = 0;
    for (name, (rs, _)) in &theirs {
        if !proc_macro && (name == "proc_macro" || name == "rustc_literal_escaper") {
            continue;
        }
        let expect: BTreeSet<PathBuf> = rs.iter().filter(|p| !lazy || !is_lazy_path(p)).cloned().collect();
        let got = mine.get(name).cloned().unwrap_or_default();
        let missing: Vec<_> = expect.difference(&got).collect();
        let extra: Vec<_> = got.difference(&expect).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "{name}: rustc reads but not loaded: {missing:?}; loaded but rustc does not: {extra:?}"
        );
        total += got.len();
    }
    eprintln!("lazy={lazy} proc_macro={proc_macro}: {total} files match across {} crates", mine.len());
    // Data files (include_str!/include_bytes!): everything loaded is something rustc read, and what it read that
    // we did not is only documentation built from `concat!`/macro arguments.
    let all_other: BTreeSet<PathBuf> = theirs.values().flat_map(|(_, o)| o.iter().cloned()).collect();
    for d in &ld.data {
        assert!(all_other.contains(&normalize(&d.path)), "loaded {} but rustc did not read it", d.path.display());
    }
    let loaded: BTreeSet<PathBuf> = ld.data.iter().map(|d| normalize(&d.path)).collect();
    let unmatched: Vec<_> = all_other.difference(&loaded).filter(|p| !lazy || !is_lazy_path(p)).collect();
    for p in &unmatched {
        assert!(p.to_string_lossy().contains("/ffi/c_"), "data file rustc read but not loaded: {}", p.display());
    }
    eprintln!("{} data files loaded, {} only reachable through macro expansion", loaded.len(), unmatched.len());
}

#[test]
fn eager_load_reads_exactly_the_files_rustc_reads() {
    check_file_sets(false, false);
}

#[test]
fn lazy_load_reads_those_minus_stdarch_and_portable_simd() {
    check_file_sets(true, false);
}

#[test]
fn proc_macro_graph_matches_too() {
    check_file_sets(false, true);
}

#[test]
fn doc_includes_are_skipped_by_default() {
    let ld = load(0, |_| {});
    assert!(ld.data.is_empty(), "no data file is read by default, got {}", ld.data.len());
    eprintln!("{} documentation includes skipped", ld.stats.doc_includes_skipped);
    assert!(ld.stats.doc_includes_skipped > 10);
}
