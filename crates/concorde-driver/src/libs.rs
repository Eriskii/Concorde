//! Library crates compiled from source in the final build (docs/ARCHITECTURE.md, "Several crates").
//!
//! `concorde build lib.rs --crate-type lib` compiles nothing: it writes a small manifest (`lib<name>.rlib` in
//! `--out-dir`, or the `-o` path) that names the crate's root source, its name, edition, cfgs, overflow checks,
//! `--extern`s, search directories, compile-time environment and native libraries. A later `concorde build main.rs`
//! given `--extern name=PATH` (a manifest, or a `.rs` source taken with the main crate's settings) or `-L DIR` (where
//! `extern crate name;`, in any file of the crate, finds `libname.rlib`) reads the manifests, follows their own externs, and compiles every crate
//! from source in its one process, as it compiles the std graph. Nothing compiled is kept between runs. A library's
//! `env!` reads the environment its own build saw (recorded in the manifest), as rustc's does.

use crate::pipeline::Cfg;
use concorde_cpu::FxMap;
use std::path::{Path, PathBuf};

/// The first line of a manifest.
pub const MAGIC: &str = "concorde-lib 1";

/// The crates of the sysroot an `extern crate` may name: never looked up in `-L` directories.
const SYSROOT: &[&str] =
    &["alloc", "compiler_builtins", "core", "libc", "panic_abort", "panic_unwind", "proc_macro", "std", "test"];

/// Whether `root` (a library's root source) is in Cargo's registry cache (`$CARGO_HOME/registry/src/..`): a published
/// crate, which compiles with rustc.
pub fn in_registry(root: &Path) -> bool {
    let c: Vec<_> = root.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
    c.windows(2).any(|w| w[0] == "registry" && w[1] == "src")
}

/// One library crate as its manifest describes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Manifest {
    pub name: String,
    /// `--crate-type` (`lib`, `rlib`, `dylib`, ...): every library type is compiled into the program the same way.
    pub crate_type: String,
    pub edition: u16,
    /// The root source file (absolute), and as it was named on the library's command line (`file!`, panic locations).
    pub root: PathBuf,
    pub given: String,
    /// The crate's cfgs beyond the target's: `--cfg`s, `debug_assertions`, `overflow_checks`, `ub_checks`.
    pub cfgs: Vec<String>,
    /// `-C overflow-checks` of the library: its arithmetic checks for overflow.
    pub overflow_checks: bool,
    /// `--extern name[=path]` (path absolute) and `-L` directories (absolute), for its own dependencies.
    pub externs: Vec<(String, Option<String>)>,
    pub search: Vec<String>,
    /// What `env!` and `option_env!` read in this crate: the environment of its own build (Cargo sets `CARGO_*` and
    /// `OUT_DIR` per crate; compiletest's `rustc-env` sets an aux crate's) and its `--env-set`s, not the environment of
    /// the program's build.
    pub env: Vec<(String, String)>,
    /// `-l` native libraries the program links because of this crate.
    pub link: Vec<String>,
    /// `-L framework=DIR` / `-F DIR` framework search directories (absolute).
    pub framework_search: Vec<String>,
    /// `-l framework=NAME` macOS frameworks the program links because of this crate.
    pub frameworks: Vec<String>,
    /// `-C metadata` values: the crate's disambiguator in symbols (`disambiguator`).
    pub metadata: Vec<String>,
}

/// The disambiguator of a crate named `name` built with `-C metadata` values `metadata` (rustc's `StableCrateId` plays
/// this part): 0 (none, as for the std graph's crates) without any, else a 64-bit hash of the name and the values, never 0.
pub fn disambiguator(name: &str, metadata: &[String]) -> u64 {
    if metadata.is_empty() {
        return 0;
    }
    let mut v: Vec<&str> = metadata.iter().map(String::as_str).collect();
    v.sort_unstable();
    v.dedup();
    // FNV-1a: stable across builds and platforms.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in std::iter::once(name).chain(v) {
        for b in part.bytes().chain([0xff]) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h.max(1)
}

fn abs(p: &str) -> String {
    std::path::absolute(p).map_or_else(|_| p.to_string(), |a| a.to_string_lossy().into_owned())
}

impl Manifest {
    pub fn to_text(&self) -> String {
        let mut s = String::with_capacity(4096);
        s.push_str(MAGIC);
        s.push('\n');
        let mut line = |k: &str, v: &str| {
            s.push_str(k);
            s.push('\t');
            s.push_str(v);
            s.push('\n');
        };
        line("name", &self.name);
        line("type", &self.crate_type);
        line("edition", &self.edition.to_string());
        line("root", &self.root.to_string_lossy());
        line("given", &self.given);
        line("overflow-checks", if self.overflow_checks { "1" } else { "0" });
        for c in &self.cfgs {
            line("cfg", c);
        }
        for (n, p) in &self.externs {
            line(
                "extern",
                &match p {
                    Some(p) => format!("{n}={p}"),
                    None => n.clone(),
                },
            );
        }
        for d in &self.search {
            line("search", d);
        }
        for (k, v) in &self.env {
            line("env", &format!("{k}={v}"));
        }
        for l in &self.link {
            line("link", l);
        }
        for d in &self.framework_search {
            line("framework-search", d);
        }
        for f in &self.frameworks {
            line("framework", f);
        }
        for m in &self.metadata {
            line("metadata", m);
        }
        s
    }

    pub fn parse(text: &str) -> Result<Manifest, String> {
        let mut lines = text.lines();
        if lines.next() != Some(MAGIC) {
            return Err("not a concorde library manifest".into());
        }
        let mut m = Manifest::default();
        for l in lines {
            let Some((k, v)) = l.split_once('\t') else { continue };
            let pair = |v: &str| v.split_once('=').map(|(a, b)| (a.to_string(), b.to_string()));
            match k {
                "name" => m.name = v.into(),
                "type" => m.crate_type = v.into(),
                "edition" => m.edition = v.parse().map_err(|_| format!("bad edition `{v}`"))?,
                "root" => m.root = v.into(),
                "given" => m.given = v.into(),
                "overflow-checks" => m.overflow_checks = v == "1",
                "cfg" => m.cfgs.push(v.into()),
                "extern" => m.externs.push(match pair(v) {
                    Some((n, p)) => (n, Some(p)),
                    None => (v.into(), None),
                }),
                "search" => m.search.push(v.into()),
                "env" => m.env.extend(pair(v)),
                "link" => m.link.push(v.into()),
                "framework-search" => m.framework_search.push(v.into()),
                "framework" => m.frameworks.push(v.into()),
                "metadata" => m.metadata.push(v.into()),
                _ => {}
            }
        }
        if m.name.is_empty() || m.root.as_os_str().is_empty() {
            return Err("manifest without a name or root".into());
        }
        Ok(m)
    }
}

/// The value of `#![name = "value"]` in `src` (an inner attribute; any whitespace).
fn inner_attr(src: &str, name: &str) -> Option<String> {
    let mut rest = src;
    while let Some(i) = rest.find("#!") {
        let after = rest[i + 2..].trim_start();
        rest = &rest[i + 2..];
        let Some(a) = after.strip_prefix('[') else { continue };
        let Some(a) = a.trim_start().strip_prefix(name) else { continue };
        let Some(a) = a.trim_start().strip_prefix('=') else { continue };
        let Some(a) = a.trim_start().strip_prefix('"') else { continue };
        return a.split('"').next().map(str::to_string);
    }
    None
}

/// The crate name rustc gives `file`: `--crate-name`, else `#![crate_name = ".."]`, else the file stem with `-` as `_`.
pub fn crate_name(file: &Path, src: &str, given: Option<&str>) -> String {
    given
        .map(str::to_string)
        .or_else(|| inner_attr(src, "crate_name"))
        .unwrap_or_else(|| file.file_stem().map_or("main".into(), |s| s.to_string_lossy().replace('-', "_")))
}

/// The crate type: `--crate-type`, else `#![crate_type = ".."]`, else `bin`.
pub fn crate_type(src: &str, given: Option<&str>) -> String {
    given.map(str::to_string).or_else(|| inner_attr(src, "crate_type")).unwrap_or_else(|| "bin".into())
}

/// The names of `extern crate NAME` items in `src` (by words: comments and dead code included, which only loads a
/// crate the program does not use).
pub fn extern_crates(src: &str) -> Vec<String> {
    let mut v: Vec<String> = vec![];
    if !src.contains("extern") {
        return v;
    }
    let (mut prev2, mut prev1) = ("", "");
    for w in src.split(|c: char| !(c.is_alphanumeric() || c == '_')).filter(|w| !w.is_empty()) {
        if prev2 == "extern" && prev1 == "crate" && w != "self" && !v.iter().any(|x| x == w) {
            v.push(w.to_string());
        }
        prev2 = prev1;
        prev1 = w;
    }
    v
}

/// The library step: the manifest of `cfg.file` as a crate of type `ty`, written to `cfg.out`.
pub fn write_manifest(cfg: &Cfg, ty: &str) -> Result<(), String> {
    let m = manifest_of(cfg, ty)?;
    let out = if cfg.out.is_empty() {
        Path::new(cfg.out_dir.as_deref().unwrap_or(".")).join(format!("lib{}.rlib", m.name))
    } else {
        PathBuf::from(&cfg.out)
    };
    std::fs::write(&out, m.to_text()).map_err(|e| format!("{}: {e}", out.display()))
}

/// The manifest of `cfg.file` as a crate of type `ty`: its settings, and the environment of this process.
pub fn manifest_of(cfg: &Cfg, ty: &str) -> Result<Manifest, String> {
    let root = std::fs::canonicalize(&cfg.file).map_err(|e| format!("{}: {e}", cfg.file))?;
    let src = std::fs::read_to_string(&root).map_err(|e| format!("{}: {e}", cfg.file))?;
    manifest_of_src(cfg, ty, &root, &src)
}

/// Like `manifest_of`, reusing already-read root source text `src` (avoids reading `lib.rs` twice in `rustc.rs`).
pub fn manifest_of_src(cfg: &Cfg, ty: &str, root: &Path, src: &str) -> Result<Manifest, String> {
    let name = crate_name(root, src, cfg.crate_name.as_deref());
    let mut env: Vec<(String, String)> = cfg.env_set.clone();
    let n_set = env.len();
    for (k, v) in std::env::vars() {
        if !env[..n_set].iter().any(|e| e.0 == k) {
            env.push((k, v));
        }
    }
    env.sort_unstable();
    let m = Manifest {
        name,
        crate_type: ty.to_string(),
        edition: cfg.edition,
        root: root.to_path_buf(),
        given: cfg.shown_path(&cfg.file),
        cfgs: cfg.user_cfgs(),
        overflow_checks: cfg.overflow_checks,
        externs: cfg.externs.iter().map(|(n, p)| (n.clone(), p.as_deref().map(abs))).collect(),
        search: cfg.lib_dirs.iter().map(|d| abs(d)).collect(),
        env,
        link: cfg.libs.clone(),
        framework_search: cfg.framework_dirs.iter().map(|d| abs(d)).collect(),
        frameworks: cfg.frameworks.clone(),
        metadata: cfg.metadata.clone(),
    };
    Ok(m)
}

/// The libraries of a build: every crate the user crate names, transitively, each once.
#[derive(Debug, Default)]
pub struct Graph {
    pub libs: Vec<Manifest>,
    /// Per library: `(extern name, index in libs)` of its dependencies.
    pub deps: Vec<Vec<(String, usize)>>,
    /// The user crate's dependencies among the libraries.
    pub user: Vec<(String, usize)>,
    /// Per library: the manifest (or source) it was read from.
    pub paths: Vec<PathBuf>,
}

struct Walk<'a> {
    cfg: &'a Cfg,
    g: Graph,
    /// A manifest's (or source's) canonical path -> its index.
    seen: FxMap<PathBuf, usize>,
}

impl Walk<'_> {
    /// The manifest at `path`: a manifest file, or a `.rs` source taken as a library with the main crate's settings.
    fn manifest(&self, path: &Path) -> Result<Manifest, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("--extern {}: {e}", path.display()))?;
        let text = String::from_utf8_lossy(&bytes);
        if text.starts_with(MAGIC) {
            return Manifest::parse(&text).map_err(|e| format!("{}: {e}", path.display()));
        }
        if path.extension().is_some_and(|e| e == "rs") {
            let root = std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let c = self.cfg;
            return Ok(Manifest {
                name: crate_name(&root, &text, None),
                crate_type: "lib".into(),
                edition: c.edition,
                root,
                given: path.to_string_lossy().into_owned(),
                cfgs: c.user_cfgs(),
                overflow_checks: c.overflow_checks,
                search: c.lib_dirs.iter().map(|d| abs(d)).collect(),
                framework_search: c.framework_dirs.iter().map(|d| abs(d)).collect(),
                frameworks: c.frameworks.clone(),
                // Compiled with the program, in its environment.
                env: c.env_set.iter().cloned().chain(std::env::vars()).collect(),
                ..Default::default()
            });
        }
        Err(format!(
            "{}: not a library crate (a `.rs` source or a manifest of `concorde build --crate-type lib`)",
            path.display()
        ))
    }

    /// `lib<name>.rlib` (or `.rmeta`, `.dylib`) holding a manifest in one of `search`.
    fn find(search: &[String], name: &str) -> Option<PathBuf> {
        for d in search {
            for ext in ["rlib", "rmeta", "dylib"] {
                let p = Path::new(d).join(format!("lib{name}.{ext}"));
                // Only its first bytes: a directory may hold rustc's own (large) libraries too.
                let mut head = [0u8; MAGIC.len()];
                let ok = std::fs::File::open(&p).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut head));
                if ok.is_ok() && head == *MAGIC.as_bytes() {
                    return Some(p);
                }
            }
        }
        None
    }

    /// The dependencies of a crate with root `root`, `--extern`s `externs` and search directories `search`: its
    /// `--extern`s, then each `extern crate NAME` of its files that a search directory holds. The files are its root
    /// and, unless Cargo builds it (`cargo`: Cargo names every dependency with `--extern`), its modules' files
    /// (`modwalk`).
    fn deps(
        &mut self,
        root: &Path,
        externs: &[(String, Option<String>)],
        search: &[String],
        cargo: bool,
        depth: u32,
    ) -> Result<Vec<(String, usize)>, String> {
        if depth > 64 {
            return Err("library crates nested more than 64 deep (a cycle?)".into());
        }
        let mut wanted: Vec<(String, PathBuf)> = vec![];
        for (n, p) in externs {
            let path = match p {
                Some(p) => PathBuf::from(p),
                None if SYSROOT.contains(&n.as_str()) => continue,
                None => Self::find(search, n).ok_or_else(|| format!("--extern {n}: no library `{n}` found"))?,
            };
            wanted.push((n.clone(), path));
        }
        if !search.is_empty() {
            let files = if cargo {
                vec![(root.to_path_buf(), std::fs::read_to_string(root).unwrap_or_default())]
            } else {
                crate::modwalk::crate_files(root)
            };
            for n in files.iter().flat_map(|f| extern_crates(&f.1)) {
                if SYSROOT.contains(&n.as_str()) || wanted.iter().any(|w| w.0 == n) {
                    continue;
                }
                if let Some(p) = Self::find(search, &n) {
                    wanted.push((n, p));
                }
            }
        }
        let mut out = vec![];
        for (n, path) in wanted {
            // Cargo names a library `lib<name>-H.rmeta` to the libraries that depend on it (pipelining) and
            // `lib<name>-H.rlib` to the binary: the same manifest, one crate (two made `syn`'s `ToTokens` impls a
            // different trait from the program's `quote::ToTokens`).
            let key = std::fs::canonicalize(&path).unwrap_or(path.clone());
            let key = match key.extension().and_then(|e| e.to_str()) {
                Some("rlib" | "rmeta") => key.with_extension(""),
                _ => key,
            };
            let i = match self.seen.get(&key) {
                Some(&i) => i,
                None => {
                    let m = self.manifest(&path)?;
                    let i = self.g.libs.len();
                    self.seen.insert(key, i);
                    self.g.libs.push(m.clone());
                    self.g.deps.push(vec![]);
                    self.g.paths.push(path.clone());
                    let cargo = m.env.iter().any(|e| e.0 == "CARGO_PKG_NAME");
                    let d = self.deps(&m.root, &m.externs, &m.search, cargo, depth + 1)?;
                    self.g.deps[i] = d;
                    i
                }
            };
            out.push((n, i));
        }
        Ok(out)
    }
}

/// The library graph of a build of `root` (the user crate's root file) with `cfg`'s `--extern`s and `-L`s.
pub fn graph(root: &Path, cfg: &Cfg) -> Result<Graph, String> {
    let mut w = Walk { cfg, g: Graph::default(), seen: FxMap::default() };
    let search: Vec<String> = cfg.lib_dirs.iter().map(|d| abs(d)).collect();
    let cargo = std::env::var_os("CARGO_PKG_NAME").is_some();
    w.g.user = w.deps(root, &cfg.externs, &search, cargo, 0)?;
    Ok(w.g)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trips() {
        let m = Manifest {
            name: "foo".into(),
            crate_type: "lib".into(),
            edition: 2018,
            root: "/a/b/foo.rs".into(),
            given: "b/foo.rs".into(),
            cfgs: vec!["debug_assertions".into(), "feature=a b".into()],
            overflow_checks: true,
            externs: vec![("bar".into(), Some("/x/libbar.rlib".into())), ("baz".into(), None)],
            search: vec!["/x".into()],
            env: vec![("CARGO_PKG_NAME".into(), "foo".into())],
            link: vec!["m".into()],
            framework_search: vec!["/Library/Frameworks".into()],
            frameworks: vec!["Metal".into(), "AppKit".into()],
            metadata: vec!["0123abcd".into()],
        };
        assert_eq!(Manifest::parse(&m.to_text()).unwrap(), m);
        assert!(Manifest::parse("fn main() {}").is_err());
    }

    #[test]
    fn disambiguators() {
        assert_eq!(disambiguator("foo", &[]), 0);
        let a = disambiguator("foo", &["1".into()]);
        assert!(a != 0 && a != disambiguator("foo", &["2".into()]) && a != disambiguator("bar", &["1".into()]));
        assert_eq!(disambiguator("foo", &["1".into(), "2".into()]), disambiguator("foo", &["2".into(), "1".into()]));
    }

    #[test]
    fn scans_sources() {
        let src = "#![crate_name = \"bar\"]\n#![crate_type=\"rlib\"]\nextern crate a;\n#[macro_use] extern crate b as c;\nextern crate self as me;\n";
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), src, None), "bar");
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), "", None), "foo_bar");
        assert_eq!(crate_name(Path::new("x/foo-bar.rs"), src, Some("q")), "q");
        assert_eq!(crate_type(src, None), "rlib");
        assert_eq!(crate_type("", None), "bin");
        assert_eq!(extern_crates(src), ["a", "b"]);
    }
}
