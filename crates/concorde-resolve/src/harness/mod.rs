//! Test harness: builds a [`ResolveInput`] from crate sources on disk without the front. It discovers modules with a
//! small cfg evaluator, lexes and parses every file with the GPU stages, marks cfg-dead nodes, and ignores everything
//! macros would generate. The tests of this crate, of concorde-ty and of a few later stages use it to run the resolver
//! (and the type stage) on their own; the compiler's inputs come from `concorde-load` and `concorde-front`.

pub mod cfg;
pub mod discover;
pub mod oracle;
pub mod parsed;
pub mod stdgraph;

use crate::input::{ArenaView, CrateInfo, ModFile, ResolveInput, WellKnown};
use cfg::{CfgSet, eval_cfg_attr};
use concorde_cpu::FxMap;
use concorde_gpu::GpuBuffer;
use concorde_syntax::ast;
pub use parsed::{Parsed, Stack};
use std::path::PathBuf;

/// One crate to load.
#[derive(Clone, Debug)]
pub struct CrateSpec {
    pub name: String,
    pub root: PathBuf,
    pub edition: u32,
    /// `(extern name, index of the crate in the spec list)`.
    pub deps: Vec<(String, usize)>,
    pub features: Vec<String>,
    /// Plain `--cfg name` flags (build script cfgs).
    pub cfgs: Vec<String>,
    /// `debug_assertions` (cargo's dev profile, which the oracle recipe uses, has it on).
    pub debug_assertions: bool,
    pub no_core: bool,
    pub no_std: bool,
}

/// All crates, lexed and parsed into one arena.
pub struct Corpus {
    pub specs: Vec<CrateSpec>,
    pub parsed: Parsed,
    /// Files of each crate: `[crate_files[k], crate_files[k + 1])` index `parsed.paths`.
    pub crate_files: Vec<usize>,
    pub crates: Vec<CrateInfo>,
    pub mod_files: Vec<ModFile>,
    pub dead: GpuBuffer<u32>,
    pub n_dead_roots: usize,
    pub wk: WellKnown,
    /// Crate names that never occur in any source get ids past the symbol table; `crate_sym_names[i]` is the text of
    /// id `n_lex_symbols + i`.
    pub crate_sym_names: Vec<String>,
    pub n_lex_symbols: usize,
}

impl Corpus {
    pub fn build(stack: &Stack, specs: Vec<CrateSpec>) -> Result<Corpus, String> {
        Corpus::build_opts(stack, specs, false)
    }

    /// `bodies`: the final parse includes the bodies (see `bodies.rs` of this crate).
    pub fn build_opts(stack: &Stack, specs: Vec<CrateSpec>, bodies: bool) -> Result<Corpus, String> {
        let mut all_files = Vec::new();
        let mut all_editions = Vec::new();
        let mut crate_files = vec![0];
        let mut decls = Vec::new(); // (global parent file, local tok, global child file)
        let mut cfgs = Vec::new();
        for s in &specs {
            let feats: Vec<&str> = s.features.iter().map(String::as_str).collect();
            let mut cfg = CfgSet::darwin_aarch64(&feats);
            for c in &s.cfgs {
                cfg.add_name(c);
            }
            if s.debug_assertions {
                cfg.add_name("debug_assertions");
            }
            let d = discover::discover(stack, &s.root, &cfg, s.edition as u16)?;
            let base = all_files.len();
            for dc in &d.decls {
                decls.push((base + dc.parent, dc.tok, base + dc.child));
            }
            all_editions.resize(all_files.len() + d.files.len(), s.edition as u16);
            all_files.extend(d.files);
            crate_files.push(all_files.len());
            cfgs.push(cfg);
        }
        let parsed = stack.parse_files_editions(&all_files, &all_editions, bodies)?;
        let n = parsed.ast.n_nodes;
        let (head, size, tlo) = (parsed.ast.head.as_slice(), parsed.ast.size.as_slice(), parsed.ast.tok_lo.as_slice());
        // Arena node of the FILE of every file.
        let mut file_node = vec![u32::MAX; all_files.len()];
        for i in 0..n {
            if ast::kind_of(head[i]) == ast::FILE {
                let f = parsed.file_tok.partition_point(|&t| t <= tlo[i]) - 1;
                file_node[f] = i as u32;
            }
        }
        // `mod name;` nodes by global token.
        let mod_node_at = |tok: u32| -> Option<u32> {
            let mut i = tlo[..n].partition_point(|&t| t < tok);
            while i < n && tlo[i] == tok {
                if ast::kind_of(head[i]) == ast::MOD {
                    return Some(i as u32);
                }
                i += 1;
            }
            None
        };
        let mut mod_files = Vec::new();
        for &(pf, tok, cf) in &decls {
            let gtok = parsed.file_tok[pf] + tok;
            let (Some(decl), fnode) = (mod_node_at(gtok), file_node[cf]) else {
                return Err(format!("no MOD node at token {gtok} of {}", all_files[pf].display()));
            };
            if fnode != u32::MAX {
                mod_files.push(ModFile { decl_node: decl, file_node: fnode });
            }
        }
        mod_files.sort_by_key(|m| m.file_node);
        // cfg: mark every node whose leading attributes include a false `cfg`.
        let crate_of_file: Vec<usize> =
            (0..all_files.len()).map(|f| crate_files.partition_point(|&s| s <= f) - 1).collect();
        let mut dead = vec![0u32; n];
        let mut n_dead_roots = 0;
        for i in 0..n {
            let k = ast::kind_of(head[i]);
            if k == ast::FILE || k == ast::ATTR || i + 1 >= n || size[i] < 2 || ast::kind_of(head[i + 1]) != ast::ATTR {
                continue;
            }
            let f = parsed.file_tok.partition_point(|&t| t <= tlo[i]) - 1;
            let cfg = &cfgs[crate_of_file[f]];
            let mut c = i + 1;
            while c < i + size[i] as usize && ast::kind_of(head[c]) == ast::ATTR {
                if eval_cfg_attr(&parsed, tlo[c] as usize, parsed.ast.tok_hi.as_slice()[c] as usize, cfg) == Some(false)
                {
                    dead[i] = 1;
                    n_dead_roots += 1;
                    break;
                }
                c = c.saturating_add((size[c] as usize).max(1));
            }
        }
        let dead = stack.ctx.upload_slice(&dead)?;
        // Crates: arena ranges, names, extern preludes.
        let syms = parsed.symbol_map();
        let n_lex = parsed.lex.symbol_count();
        // Names the resolver needs that may never occur in the sources (crate names, `std`, `prelude`, ..) get ids
        // past the symbol table; the real pipeline pre-seeds them in the lexer.
        let extra = std::cell::RefCell::new(Vec::<String>::new());
        let sym = |s: &str| syms.get(s.as_bytes()).copied();
        let sym_or_extra = |s: &str| -> u32 {
            sym(s).unwrap_or_else(|| {
                let mut e = extra.borrow_mut();
                let i = e.iter().position(|x| x == s).unwrap_or_else(|| {
                    e.push(s.to_string());
                    e.len() - 1
                });
                (n_lex + i) as u32
            })
        };
        let injected = ["std", "core", "prelude", "rust_2015", "rust_2018", "rust_2021", "rust_2024"];
        let wk = WellKnown::from_lookup(|s| if injected.contains(&s) { Some(sym_or_extra(s)) } else { sym(s) });
        let mut crates = Vec::new();
        for (k, s) in specs.iter().enumerate() {
            let (f0, f1) = (crate_files[k], crate_files[k + 1]);
            let node_lo = file_node[f0];
            let node_hi = if f1 < all_files.len() { file_node[f1] } else { n as u32 };
            let mut ext: Vec<(u32, u32)> = Vec::new();
            for (name, idx) in &s.deps {
                ext.push((sym_or_extra(name), *idx as u32));
            }
            let mut push_named = |name: &str| {
                if let Some(idx) = specs.iter().position(|c| c.name == name) {
                    let id = sym_or_extra(name);
                    if !ext.iter().any(|e| e.0 == id) && idx != k {
                        ext.push((id, idx as u32));
                    }
                }
            };
            if !s.no_core {
                push_named("core");
                if !s.no_std {
                    push_named("std");
                }
            }
            ext.sort_unstable();
            let std_idx = specs.iter().position(|c| c.name == "std").map(|i| i as u32);
            let macro_use = if !s.no_core && !s.no_std && std_idx.is_some_and(|i| i as usize != k) {
                vec![std_idx.unwrap()]
            } else {
                vec![]
            };
            crates.push(CrateInfo {
                name: sym_or_extra(&s.name),
                root_node: file_node[f0],
                node_lo,
                node_hi,
                edition: s.edition,
                no_core: s.no_core,
                no_std: s.no_std,
                extern_prelude: ext,
                macro_use,
            });
        }
        let crate_sym_names = extra.into_inner();
        Ok(Corpus {
            specs,
            parsed,
            crate_files,
            crates,
            mod_files,
            dead,
            n_dead_roots,
            wk,
            crate_sym_names,
            n_lex_symbols: n_lex,
        })
    }

    pub fn input(&self) -> ResolveInput<'_> {
        ResolveInput {
            arena: ArenaView::of(&self.parsed.ast),
            crates: &self.crates,
            mod_files: &self.mod_files,
            dead: (self.n_dead_roots > 0 || self.dead.len() >= self.parsed.ast.n_nodes).then_some(&self.dead),
            hygiene: None,
            wk: &self.wk,
            n_symbols: self.parsed.lex.symbol_count() + self.crate_sym_names.len(),
        }
    }

    /// Arena nodes of the parsed body leaves (`FN_BODY`, `CONST_INIT`) that are not inside another body.
    pub fn body_nodes(&self) -> Vec<u32> {
        let (head, size) = (self.parsed.ast.head.as_slice(), self.parsed.ast.size.as_slice());
        let mut v = Vec::new();
        let mut i = 0;
        while i < self.parsed.ast.n_nodes {
            let kd = ast::kind_of(head[i]);
            if (kd == ast::FN_BODY || kd == ast::CONST_INIT) && size[i] > 1 {
                v.push(i as u32);
            }
            i += 1;
        }
        v
    }

    /// Number of ids that have text (lexer symbols and synthetic names); gensyms start here.
    pub fn sym_text_count(&self) -> u32 {
        (self.n_lex_symbols + self.crate_sym_names.len()) as u32
    }

    /// Text of a symbol id of this corpus (lexer symbols, then the synthetic crate names).
    pub fn sym_text(&self, id: u32) -> String {
        let id = id as usize;
        if id < self.n_lex_symbols {
            self.parsed.sym_text(id as u32)
        } else {
            self.crate_sym_names.get(id - self.n_lex_symbols).cloned().unwrap_or_else(|| format!("_gensym{id}"))
        }
    }

    /// The bytes behind `sym_text` (borrowed for lexer symbols and synthetic names).
    pub fn sym_bytes(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
        let i = id as usize;
        if i < self.n_lex_symbols {
            std::borrow::Cow::Borrowed(self.parsed.lex.symbol_text(self.parsed.src(), id))
        } else {
            match self.crate_sym_names.get(i - self.n_lex_symbols) {
                Some(s) => std::borrow::Cow::Borrowed(s.as_bytes()),
                None => std::borrow::Cow::Owned(format!("_gensym{id}").into_bytes()),
            }
        }
    }

    /// `sym_bytes` with the buffers looked up once (each `GpuBuffer::as_slice` is a Metal call), for loops over many
    /// symbols.
    pub fn sym_bytes_fn<'a>(&'a self) -> impl Fn(u32) -> std::borrow::Cow<'a, [u8]> + 'a {
        let (lo, hi, src) = (self.parsed.lex.sym_lo.as_slice(), self.parsed.lex.sym_hi.as_slice(), self.parsed.src());
        move |id| {
            let i = id as usize;
            if i < self.n_lex_symbols {
                std::borrow::Cow::Borrowed(if lo[i] == u32::MAX {
                    concorde_lex::sym::PRESEEDED.get(i).map_or(&[][..], |s| s.as_bytes())
                } else {
                    &src[lo[i] as usize..hi[i] as usize]
                })
            } else {
                self.sym_bytes(id)
            }
        }
    }

    /// Symbol ids by text of the final lex.
    pub fn symbols(&self) -> FxMap<Vec<u8>, u32> {
        self.parsed.symbol_map()
    }
}

/// Writes a tiny crate (`files` are `(relative path, source)`) under `dir` and returns its spec. For unit tests:
/// the crates are `no_core` unless `std_like` is set, so the tests control their own preludes.
pub fn write_crate(
    dir: &std::path::Path,
    name: &str,
    files: &[(&str, &str)],
    edition: u32,
    deps: &[(&str, usize)],
) -> CrateSpec {
    for (rel, src) in files {
        let p = dir.join(name).join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, src).unwrap();
    }
    CrateSpec {
        name: name.to_string(),
        root: dir.join(name).join(files[0].0),
        edition,
        deps: deps.iter().map(|(n, i)| (n.to_string(), *i)).collect(),
        features: vec![],
        cfgs: vec![],
        debug_assertions: false,
        no_core: true,
        no_std: true,
    }
}
