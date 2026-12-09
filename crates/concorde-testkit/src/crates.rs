//! Crates corpus: popular pure-Rust crates at pinned versions, vendored into `corpus/crates` with
//! a temporary Cargo project and `cargo vendor`, plus a record of which have `build.rs` / proc-macro deps.

use crate::json::Json;
use crate::paths;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;
use std::process::Command;

/// (name, pinned version). Mostly leaf crates with no `build.rs` and no proc-macro dependencies; the last four
/// are deliberate counter-examples (`build.rs`, proc-macro dependency) to exercise those code paths.
pub const CRATES: &[(&str, &str)] = &[
    ("adler2", "2.0.1"),
    ("aho-corasick", "1.1.5"),
    ("arrayvec", "0.7.9"),
    ("base64", "0.23.1"),
    ("bitflags", "2.13.2"),
    ("bumpalo", "3.20.4"),
    ("byteorder", "1.5.1"),
    ("bytes", "1.12.2"),
    ("cfg-if", "1.0.5"),
    ("data-encoding", "2.11.1"),
    ("either", "1.19.0"),
    ("fastrand", "2.5.0"),
    ("fixedbitset", "0.5.9"),
    ("fnv", "1.0.7"),
    ("foldhash", "0.2.0"),
    ("fxhash", "0.2.1"),
    ("glob", "0.3.4"),
    ("hashbrown", "0.17.2"),
    ("heck", "0.5.0"),
    ("hex", "0.4.3"),
    ("humantime", "2.4.0"),
    ("indexmap", "2.14.2"),
    ("itertools", "0.15.0"),
    ("itoa", "1.0.19"),
    ("lazy_static", "1.5.1"),
    ("linked-hash-map", "0.5.6"),
    ("lru", "0.19.2"),
    ("md5", "0.8.1"),
    ("memchr", "2.8.4"),
    ("nom", "8.0.0"),
    ("once_cell", "1.21.4"),
    ("percent-encoding", "2.3.2"),
    ("pin-project-lite", "0.2.19"),
    ("regex-syntax", "0.8.12"),
    ("rustc-hash", "2.1.4"),
    ("ryu", "1.0.23"),
    ("scopeguard", "1.2.0"),
    ("semver", "1.0.28"),
    ("sha1_smol", "1.0.1"),
    ("shlex", "2.0.1"),
    ("siphasher", "1.0.4"),
    ("slab", "0.4.12"),
    ("smallvec", "1.16.6"),
    ("static_assertions", "1.1.0"),
    ("strsim", "0.11.1"),
    ("tinyvec", "1.13.3"),
    ("typed-arena", "2.0.2"),
    ("unicode-ident", "1.0.27"),
    ("unicode-segmentation", "1.13.3"),
    ("unicode-width", "0.2.3"),
    ("unicode-xid", "0.2.6"),
    ("utf8parse", "0.2.2"),
    // Counter-examples:
    ("crc32fast", "1.5.6"),
    ("libm", "0.2.16"),
    ("num-traits", "0.2.19"),
    ("serde", "1.0.229"),
    ("anyhow", "1.0.105"),
    ("thiserror", "2.0.21"),
];

pub struct CrateInfo {
    pub name: String,
    pub version: String,
    pub edition: String,
    pub rust_version: Option<String>,
    /// The crate has a build script.
    pub build_rs: bool,
    /// The crate itself is a proc-macro crate.
    pub proc_macro: bool,
    /// Transitive normal+build dependencies (default features) that are proc-macro crates.
    pub proc_macro_deps: Vec<String>,
    /// Transitive dependencies (not counting the crate itself) that have a build script.
    pub build_rs_deps: Vec<String>,
    pub dep_count: usize,
    pub rs_files: usize,
    pub loc: usize,
    pub dir: String,
}

impl CrateInfo {
    pub fn pure(&self) -> bool {
        !self.build_rs && self.proc_macro_deps.is_empty() && self.build_rs_deps.is_empty() && !self.proc_macro
    }

    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("name", Json::str(&self.name)),
            ("version", Json::str(&self.version)),
            ("edition", Json::str(&self.edition)),
            ("rust_version", Json::opt_str(&self.rust_version)),
            ("build_rs", Json::Bool(self.build_rs)),
            ("proc_macro", Json::Bool(self.proc_macro)),
            ("proc_macro_deps", Json::strs(&self.proc_macro_deps)),
            ("build_rs_deps", Json::strs(&self.build_rs_deps)),
            ("dep_count", Json::Int(self.dep_count as i64)),
            ("rs_files", Json::Int(self.rs_files as i64)),
            ("loc", Json::Int(self.loc as i64)),
            ("dir", Json::str(&self.dir)),
        ])
    }
}

fn cargo(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(paths::cargo_path())
        .current_dir(dir)
        .env("RUSTC", paths::rustc_path())
        .args(args)
        .output()
        .map_err(|e| format!("cannot run cargo: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let err: Vec<&str> = err.lines().filter(|l| !l.starts_with("warning: patch")).collect();
        return Err(format!("cargo {} failed:\n{}", args.join(" "), err.join("\n")));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// (files, lines) of the crate's `.rs` sources, leaving out tests, benches and examples.
fn count_rs(dir: &Path) -> (usize, usize) {
    let (mut files, mut loc) = (0, 0);
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                if !matches!(name.as_str(), "tests" | "benches" | "examples" | "target" | "fuzz") {
                    stack.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "rs") {
                files += 1;
                loc += fs::read_to_string(&p).map(|s| s.lines().count()).unwrap_or(0);
            }
        }
    }
    (files, loc)
}

fn has_kind(pkg: &Json, kind: &str) -> bool {
    pkg.get("targets")
        .map(|t| t.as_arr().iter().any(|t| t.strs_field("kind").iter().any(|k| k == kind)))
        .unwrap_or(false)
}

/// Analyse `cargo metadata` output for the pinned crates (default features).
pub fn analyse(meta: &Json, vendor: &Path) -> Vec<CrateInfo> {
    let pkgs: HashMap<String, &Json> = meta
        .get("packages")
        .map(|p| p.as_arr().iter().filter_map(|p| Some((p.str_field("id")?, p))).collect())
        .unwrap_or_default();
    let nodes: HashMap<String, &Json> = meta
        .get("resolve")
        .and_then(|r| r.get("nodes"))
        .map(|n| n.as_arr().iter().filter_map(|n| Some((n.str_field("id")?, n))).collect())
        .unwrap_or_default();
    let by_nv: HashMap<(String, String), &String> =
        pkgs.iter().filter_map(|(id, p)| Some(((p.str_field("name")?, p.str_field("version")?), id))).collect();
    let mut out = vec![];
    for (name, version) in CRATES {
        let Some(id) = by_nv.get(&(name.to_string(), version.to_string())) else { continue };
        let pkg = pkgs[id.as_str()];
        // Transitive closure over normal and build dependencies.
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut stack = vec![(*id).clone()];
        while let Some(cur) = stack.pop() {
            let Some(node) = nodes.get(&cur) else { continue };
            for d in node.get("deps").map(Json::as_arr).unwrap_or(&[]) {
                let kinds = d.get("dep_kinds").map(Json::as_arr).unwrap_or(&[]);
                // Normal and build edges only; `cfg(any())` edges (never active) are version-sync tricks.
                let live = kinds.iter().any(|k| {
                    k.str_field("kind").as_deref() != Some("dev")
                        && k.str_field("target").as_deref() != Some("cfg(any())")
                });
                let Some(dep) = d.str_field("pkg") else { continue };
                if live && seen.insert(dep.clone()) {
                    stack.push(dep);
                }
            }
        }
        let named = |pred: &dyn Fn(&Json) -> bool| -> Vec<String> {
            let mut v: Vec<String> = seen
                .iter()
                .filter_map(|s| pkgs.get(s.as_str()))
                .filter(|p| pred(p))
                .filter_map(|p| Some(format!("{} {}", p.str_field("name")?, p.str_field("version")?)))
                .collect();
            v.sort();
            v
        };
        let dir = vendor.join(format!("{name}-{version}"));
        let (rs_files, loc) = count_rs(&dir);
        out.push(CrateInfo {
            name: name.to_string(),
            version: version.to_string(),
            edition: pkg.str_field("edition").unwrap_or_default(),
            rust_version: pkg.str_field("rust_version"),
            build_rs: has_kind(pkg, "custom-build"),
            proc_macro: has_kind(pkg, "proc-macro"),
            proc_macro_deps: named(&|p| has_kind(p, "proc-macro")),
            build_rs_deps: named(&|p| has_kind(p, "custom-build")),
            dep_count: seen.len(),
            rs_files,
            loc,
            dir: dir.display().to_string(),
        });
    }
    out
}

pub fn fetch_crates() -> Result<(), String> {
    let base = paths::crates_dir();
    let project = base.join(".project");
    let vendor = base.join("vendor");
    fs::create_dir_all(project.join("src")).map_err(|e| e.to_string())?;
    let mut manifest = String::from(
        "[package]\nname = \"concorde-crates-corpus\"\nversion = \"0.0.0\"\nedition = \"2021\"\npublish = false\n\n[workspace]\n\n[dependencies]\n",
    );
    for (n, v) in CRATES {
        manifest.push_str(&format!("{n} = \"={v}\"\n"));
    }
    fs::write(project.join("Cargo.toml"), manifest).map_err(|e| e.to_string())?;
    fs::write(project.join("src/lib.rs"), "").map_err(|e| e.to_string())?;
    let _ = fs::remove_dir_all(&vendor);
    cargo(&project, &["vendor", "--versioned-dirs", vendor.to_str().unwrap()])?;
    let meta = cargo(&project, &["metadata", "--format-version", "1", "--locked"])?;
    let infos = analyse(&Json::parse(&meta)?, &vendor);
    let text: String = infos.iter().map(|c| c.to_json().to_line() + "\n").collect();
    fs::write(base.join("crates.jsonl"), text).map_err(|e| e.to_string())?;
    print_summary(&infos, &vendor);
    Ok(())
}

pub fn print_summary(infos: &[CrateInfo], vendor: &Path) {
    let (files, _, bytes) = crate::fetch::dir_stats(vendor, false);
    let vendored = fs::read_dir(vendor).map(|r| r.count()).unwrap_or(0);
    println!(
        "{} pinned crates analysed ({} wanted); vendor dir holds {vendored} packages incl. transitive deps, {files} files, {}",
        infos.len(),
        CRATES.len(),
        crate::fetch::human_bytes(bytes)
    );
    println!("\n{:<22} {:<10} {:>5} {:>7}  notes", "crate", "version", "deps", "loc");
    for c in infos {
        let mut notes = vec![];
        if c.build_rs {
            notes.push("build.rs".to_string());
        }
        if c.proc_macro {
            notes.push("is proc-macro".to_string());
        }
        if !c.build_rs_deps.is_empty() {
            notes.push(format!("build.rs deps: {}", c.build_rs_deps.join(", ")));
        }
        if !c.proc_macro_deps.is_empty() {
            notes.push(format!("proc-macro deps: {}", c.proc_macro_deps.join(", ")));
        }
        println!("{:<22} {:<10} {:>5} {:>7}  {}", c.name, c.version, c.dep_count, c.loc, notes.join("; "));
    }
    let pure = infos.iter().filter(|c| c.pure()).count();
    println!("\n{pure} of {} have no build.rs (own or transitive) and no proc-macro dependency", infos.len());
}
