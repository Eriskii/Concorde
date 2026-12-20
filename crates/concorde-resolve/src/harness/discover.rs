//! Module discovery for one crate: parse the root file, evaluate cfg on `mod name;` items, find the files by
//! Rust's rules, repeat level by level. Test harness only (`concorde-load` does this in the real pipeline).

use super::cfg::{CfgSet, eval_cfg_attr, eval_pred};
use super::parsed::{Parsed, Stack};
use concorde_cpu::FxMap;
use concorde_syntax::ast;
use std::path::{Path, PathBuf};

/// A `mod name;` declaration found in file `parent` at (file-local) token `tok`, loading file `child`.
#[derive(Clone, Copy, Debug)]
pub struct Decl {
    pub parent: usize,
    pub tok: u32,
    pub child: usize,
}

pub struct Discovered {
    pub files: Vec<PathBuf>,
    pub decls: Vec<Decl>,
}

struct Meta {
    path: PathBuf,
    /// Directory in which the nested `mod name;` of this file look for their files.
    children_dir: PathBuf,
}

fn file_meta(path: &Path, mod_rs: bool) -> Meta {
    let dir = path.parent().unwrap_or(Path::new("")).to_path_buf();
    let children_dir =
        if mod_rs { dir } else { dir.join(path.file_stem().map(|s| s.to_os_string()).unwrap_or_default()) };
    Meta { path: path.to_path_buf(), children_dir }
}

/// The attributes of node `i` as token ranges: leading `ATTR` children.
fn attrs(p: &Parsed, i: usize) -> Vec<(usize, usize)> {
    let size = p.ast.size.as_slice();
    let (tlo, thi) = (p.ast.tok_lo.as_slice(), p.ast.tok_hi.as_slice());
    let mut v = Vec::new();
    let mut c = i + 1;
    while c < i + size[i] as usize && p.kind(c) == ast::ATTR {
        v.push((tlo[c] as usize, thi[c] as usize));
        c = c.saturating_add((size[c] as usize).max(1));
    }
    v
}

/// Whether node `i` and all its inline `mod` ancestors survive cfg; also collects the inline ancestors' names.
fn live_with_ancestors(p: &Parsed, i: usize, cfg: &CfgSet, memo: &mut FxMap<usize, bool>) -> (bool, Vec<String>) {
    let parent = p.ast.parent.as_slice();
    let mut names = Vec::new();
    let mut live = true;
    let mut n = i;
    loop {
        let v = *memo
            .entry(n)
            .or_insert_with(|| attrs(p, n).iter().all(|&(lo, hi)| eval_cfg_attr(p, lo, hi, cfg) != Some(false)));
        live &= v;
        if n != i && p.kind(n) == ast::MOD {
            names.push(p.sym_text(p.ast.payload.as_slice()[n]));
        }
        let up = parent[n];
        if up == u32::MAX {
            break;
        }
        n = up as usize;
    }
    names.reverse();
    (live, names)
}

fn path_attr(p: &Parsed, i: usize, cfg: &CfgSet) -> Option<String> {
    for (lo, hi) in attrs(p, i) {
        // `# [ path = "x" ]`
        if hi > lo + 4 && p.tok_text(lo + 2) == "path" && p.tok_text(lo + 3) == "=" {
            return Some(p.tok_text(lo + 4).trim_matches('"').to_string());
        }
        // `# [ cfg_attr ( pred , path = "x" ) ]`
        if hi > lo + 6 && p.tok_text(lo + 2) == "cfg_attr" && p.tok_text(lo + 3) == "(" {
            let (v, pos) = eval_pred(p, lo + 4, cfg);
            if v && pos + 3 < hi
                && p.tok_text(pos) == ","
                && p.tok_text(pos + 1) == "path"
                && p.tok_text(pos + 2) == "="
            {
                return Some(p.tok_text(pos + 3).trim_matches('"').to_string());
            }
        }
    }
    None
}

/// Finds all files of the crate rooted at `root` by BFS over the module tree.
pub fn discover(stack: &Stack, root: &Path, cfg: &CfgSet, edition: u16) -> Result<Discovered, String> {
    let mut metas = vec![file_meta(root, true)];
    let mut decls = Vec::new();
    let mut level = vec![0usize];
    while !level.is_empty() {
        let paths: Vec<PathBuf> = level.iter().map(|&f| metas[f].path.clone()).collect();
        let editions = vec![edition; paths.len()];
        let p = stack.parse_files_editions(&paths, &editions, false)?;
        let mut next = Vec::new();
        let mut memo = FxMap::default();
        let (kinds, flags_of) = (p.ast.head.as_slice(), |i: usize| ast::flags_of(p.ast.head.as_slice()[i]));
        #[allow(clippy::needless_range_loop)]
        for i in 0..p.ast.n_nodes {
            if ast::kind_of(kinds[i]) != ast::MOD || flags_of(i) & ast::F_INLINE != 0 {
                continue;
            }
            // Which file is this node in?
            let tok = p.ast.tok_lo.as_slice()[i];
            let fi = p.file_tok.partition_point(|&t| t <= tok) - 1;
            let parent_file = level[fi];
            let (live, inline_names) = live_with_ancestors(&p, i, cfg, &mut memo);
            if !live {
                continue;
            }
            let name = p.sym_text(p.ast.payload.as_slice()[i]);
            let meta = &metas[parent_file];
            let mut base = meta.children_dir.clone();
            for n in &inline_names {
                base = base.join(n);
            }
            let (child_path, mod_rs) = if let Some(rel) = path_attr(&p, i, cfg) {
                let rel_base = if inline_names.is_empty() { meta.path.parent().unwrap().to_path_buf() } else { base };
                (rel_base.join(rel), true)
            } else if base.join(format!("{name}.rs")).is_file() {
                (base.join(format!("{name}.rs")), false)
            } else {
                (base.join(&name).join("mod.rs"), true)
            };
            if !child_path.is_file() {
                return Err(format!("module `{name}` of {}: no file {}", meta.path.display(), child_path.display()));
            }
            let child = metas.len();
            metas.push(file_meta(&child_path, mod_rs));
            decls.push(Decl { parent: parent_file, tok: tok - p.file_tok[fi], child });
            next.push(child);
        }
        level = next;
    }
    Ok(Discovered { files: metas.into_iter().map(|m| m.path).collect(), decls })
}
