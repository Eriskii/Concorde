//! A corpus of std crates for the expander tests: every `.rs` file of the crate directories is lexed and parsed
//! up front; `mod name;` declarations link their file when the expander reaches them (cfg and `#[path]` decide).
#![allow(dead_code)]

use concorde_expand::arena::{NONE, k};
use concorde_expand::cfg::CfgSet;
use concorde_expand::driver::{CrateInfo, ExpandInput, Expander, ModResolver};
use concorde_expand::syntax_glue::Syn;
use concorde_expand::tok::*;
use concorde_lex::cpu::CpuLexer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// Worker threads of the CPU parser (`CONCORDE_THREADS`, default 8).
pub fn threads() -> usize {
    std::env::var("CONCORDE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
}

pub struct CrateSpec {
    pub name: &'static str,
    pub root: &'static str,
    /// Directories whose `.rs` files are loaded.
    pub dirs: &'static [&'static str],
    pub edition: u16,
    pub cfgs: &'static [&'static str],
    pub env: &'static [(&'static str, &'static str)],
    pub deps: &'static [(&'static str, &'static str)],
}

pub const CORE: CrateSpec = CrateSpec {
    name: "core",
    root: "core/src/lib.rs",
    dirs: &["core/src", "stdarch/crates/core_arch/src", "portable-simd/crates/core_simd/src"],
    edition: 2024,
    cfgs: &[],
    env: &[],
    deps: &[],
};
pub const ALLOC: CrateSpec = CrateSpec {
    name: "alloc",
    root: "alloc/src/lib.rs",
    dirs: &["alloc/src"],
    edition: 2024,
    cfgs: &[],
    env: &[],
    deps: &[("core", "core")],
};
pub const CFG_IF: CrateSpec = CrateSpec {
    name: "cfg_if",
    root: "vendor/cfg-if-1.0.4/src/lib.rs",
    dirs: &["vendor/cfg-if-1.0.4/src"],
    edition: 2018,
    cfgs: &[],
    env: &[],
    deps: &[],
};
pub const STD: CrateSpec = CrateSpec {
    name: "std",
    root: "std/src/lib.rs",
    dirs: &["std/src"],
    edition: 2024,
    cfgs: &[
        "backtrace_in_libstd",
        "feature=addr2line",
        "feature=backtrace",
        "feature=miniz_oxide",
        "feature=object",
        "feature=panic-unwind",
    ],
    env: &[("STD_ENV_ARCH", "aarch64")],
    deps: &[("alloc", "alloc"), ("core", "core"), ("cfg_if", "cfg_if")],
};

pub fn target_cfg() -> CfgSet {
    let out = std::process::Command::new("rustc")
        .env("RUSTC_BOOTSTRAP", "1")
        .args(["--print", "cfg", "-Copt-level=3"])
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let mut set = CfgSet::from_lines(text.lines());
    for n in ["debug_assertions", "overflow_checks", "ub_checks"] {
        set.set.remove(n);
    }
    set
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd {
        let p = e.unwrap().path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

pub struct Corpus {
    pub ex: Expander,
    pub syn: Syn,
    pub files: Vec<PathBuf>,
    pub file_root: HashMap<PathBuf, u32>,
    pub n_tokens: usize,
    /// Byte offset of each file in the concatenated source (`files.len() + 1` entries).
    pub file_start: Vec<u32>,
    pub lib: PathBuf,
}

pub fn load(specs: &[&CrateSpec]) -> Corpus {
    let lib = library_dir();
    let mut files: Vec<PathBuf> = vec![];
    for s in specs {
        for d in s.dirs {
            rs_files(&lib.join(d), &mut files);
        }
    }
    files.sort();
    files.dedup();
    let lexer = CpuLexer::new(8);
    let loaded = lexer.lex_paths(&files).unwrap();
    loaded.lex.check().unwrap();
    let lex = &loaded.lex;
    let toks = Toks::from_slices(lex.kind(), lex.flags(), lex.lo(), lex.hi(), lex.aux());
    let src = Source::new(loaded.src.bytes()[..*loaded.file_start.last().unwrap() as usize].to_vec());
    let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
    let mut starts = vec![];
    for f in 0..files.len() {
        starts.push(lex.file_token_start[f]);
    }
    let mut syn = Syn::new(threads()).unwrap();
    let parsed = syn.parse(&toks, 0, toks.len(), &starts).unwrap();
    assert!(parsed.errors.is_empty(), "corpus parse errors: {:?}", &parsed.errors[..parsed.errors.len().min(5)]);
    let arena = parsed.arena.into_arena();
    // Root node of each file: roots tile the arena, one per non-empty file.
    let mut file_root = HashMap::new();
    let mut root_file: HashMap<u32, usize> = HashMap::new();
    let mut i = 0;
    while i < arena.len() {
        let tl = arena.tok_lo[i];
        let f = starts.partition_point(|&s| s <= tl) - 1;
        file_root.insert(files[f].clone(), i as u32);
        root_file.insert(i as u32, f);
        i += arena.size[i] as usize;
    }
    let base_cfg = target_cfg();
    let mut crates = vec![];
    for (ci, s) in specs.iter().enumerate() {
        let _ = ci;
        let mut cfg = base_cfg.clone();
        for c in s.cfgs {
            cfg.set.insert(c.to_string());
        }
        let root = file_root[&lib.join(s.root)];
        let deps = s
            .deps
            .iter()
            .filter_map(|(n, c)| specs.iter().position(|x| x.name == *c).map(|p| (n.to_string(), p as u16)))
            .collect();
        crates.push(CrateInfo {
            name: s.name.to_string(),
            edition: s.edition,
            root,
            cfg,
            env: s.env.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            deps,
        });
    }
    let n_tokens = toks.len();
    let mut ex = Expander::new(ExpandInput { toks, src, syms, arena, crates });
    ex.files = files
        .iter()
        .zip(&loaded.file_start)
        .map(|(p, &s)| concorde_expand::driver::FileMeta { path: p.clone(), start: s })
        .collect();
    ex.mod_resolver = Some(ModResolver::new(make_resolver(files.clone(), file_root.clone(), root_file)));
    Corpus { ex, syn, files, file_root, n_tokens, file_start: loaded.file_start.clone(), lib }
}

fn make_resolver(
    files: Vec<PathBuf>,
    file_root: HashMap<PathBuf, u32>,
    root_file: HashMap<u32, usize>,
) -> impl FnMut(&Expander, u32) -> Option<u32> + Send + 'static {
    move |ex: &Expander, node: u32| {
        let a = &ex.arena;
        // Enclosing loaded file and the inline modules in between.
        let mut nest: Vec<String> = vec![];
        let mut n = a.parent[node as usize];
        let mut file = None;
        while n != NONE {
            if let Some(&f) = root_file.get(&n) {
                file = Some(f);
                break;
            }
            if a.kind(n as usize) == k::MOD {
                nest.push(ex.sym_text(a.payload[n as usize]));
            }
            n = a.parent[n as usize];
        }
        let path = &files[file?];
        nest.reverse();
        let stem = path.file_stem()?.to_str()?;
        let parent = path.parent()?;
        let is_root_like = matches!(stem, "mod" | "lib" | "main");
        let dir = if is_root_like { parent.to_path_buf() } else { parent.join(stem) };
        let name = ex.sym_text(a.payload[node as usize]);
        // `#[path = ".."]` (possibly under `cfg_attr`).
        let mut path_attr = None;
        for (lo, hi) in ex.effective_attrs(node as usize) {
            if hi >= lo + 3 && ex.toks.aux[lo] == ex.names.path && ex.toks.kind[lo + 2] == kind::LIT_STR {
                let raw = ex.src.text(ex.toks.lo[lo + 2], ex.toks.hi[lo + 2]);
                path_attr = Some(String::from_utf8_lossy(&raw[1..raw.len() - 1]).to_string());
            }
        }
        let mut cands = vec![];
        if let Some(p) = path_attr {
            let mut base = parent.to_path_buf();
            for s in &nest {
                base = base.join(s);
            }
            cands.push(base.join(p));
        } else {
            let mut base = dir;
            for s in &nest {
                base = base.join(s);
            }
            cands.push(base.join(format!("{name}.rs")));
            cands.push(base.join(&name).join("mod.rs"));
        }
        cands.iter().find_map(|c| file_root.get(&normalize(c)).copied())
    }
}

fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}
