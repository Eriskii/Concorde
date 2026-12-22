//! The macro host's build: each proc-macro crate gets `__concorde_proc_macros`, which hands the host every
//! `#[proc_macro]`, `#[proc_macro_attribute]` and `#[proc_macro_derive(Name, attributes(..))]` fn of its root module
//! (after `cfg` and `cfg_attr`, as rustc's proc-macro harness collects them) with its kind, name, helper attributes and
//! `proc_macro::bridge::client::Client`. Like the test harness it is one expansion of the crate's root `FILE` node,
//! `$crate` tokens naming `proc_macro`.

use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::builtins::split_commas;
use crate::driver::Expander;
use crate::parse::FragParser;
use crate::tok::*;

/// Marker identifier of the generated text, made `$crate` of `proc_macro` after lexing.
const PM_CRATE: &str = "__concorde_proc_macro_crate";

/// Nodes per chunk for the parallel proc-macro declaration scan.
const DECL_SCAN_CHUNK: usize = 8192;

type PmFnRec = (u8, String, Vec<String>, String);

impl Expander {
    /// Collects the proc-macro root functions of all `krates` in a single parallel pass over `0..arena.len()`,
    /// preserving exact ascending node order within each crate.
    fn pm_root_fns_all(&self, krates: &[u16], names: [u32; 3]) -> Vec<Vec<PmFnRec>> {
        let [bang, attr, derive] = names;
        let t = &self.toks;
        let a = &self.arena;
        let n = a.len();
        let mut krate_to_slot = vec![u32::MAX; self.crates.len()];
        for (j, &krate) in krates.iter().enumerate() {
            if let Some(slot) = krate_to_slot.get_mut(krate as usize) {
                *slot = j as u32;
            }
        }
        let scan_range = |lo: usize, hi: usize| -> Vec<(u32, PmFnRec)> {
            let mut found = vec![];
            for item in lo..hi {
                if a.kind(item) != k::FN || self.dead[item] != 0 || self.exp_of.contains_key(&(item as u32)) {
                    continue;
                }
                // Check that `item` is in its crate's root module (no enclosing `MOD`, `IMPL`, `TRAIT`, body, etc.)
                // and find its root `FILE` node in one allocation-free walk.
                let mut cur = a.parent[item];
                let mut root = item as u32;
                let mut in_root = true;
                while cur != NO_NODE {
                    if self.dead[cur as usize] != 0 {
                        in_root = false;
                        break;
                    }
                    match a.kind(cur as usize) {
                        k::FILE | k::ITEM_LIST | k::MACRO_CALL => {
                            root = cur;
                            cur = a.parent[cur as usize];
                        }
                        _ if self.exp_of.contains_key(&cur) => {
                            root = cur;
                            cur = a.parent[cur as usize];
                        }
                        _ => {
                            in_root = false;
                            break;
                        }
                    }
                }
                if !in_root {
                    continue;
                }
                let krate = self.root_crate_of(root).unwrap_or(0);
                let slot = krate_to_slot.get(krate as usize).copied().unwrap_or(u32::MAX);
                if slot == u32::MAX {
                    continue;
                }
                for (name, alo, ahi) in self.item_attrs(item) {
                    let fn_name = self.ident_text(a.payload[item], self.crates[krate as usize].edition);
                    if (name == bang || name == attr) && ahi == alo + 1 {
                        let kind = if name == bang { BANG } else { ATTR };
                        found.push((slot, (kind, self.sym_text(a.payload[item]), vec![], fn_name)));
                    } else if name == derive && alo + 1 < ahi && kind::is_open(t.kind[alo + 1]) {
                        let parts = split_commas(t, alo + 2, ahi - 1);
                        let Some(&(n0, _)) = parts.first() else { continue };
                        if t.kind[n0] != kind::IDENT {
                            continue;
                        }
                        let mut helpers = vec![];
                        if let Some(&(p, q)) = parts.get(1)
                            && t.kind[p] == kind::IDENT
                            && self.sym_text(t.aux[p]) == "attributes"
                            && p + 1 < q
                        {
                            for (x, _) in split_commas(t, p + 2, q - 1) {
                                if t.kind[x] == kind::IDENT {
                                    helpers.push(self.sym_text(t.aux[x]));
                                }
                            }
                        }
                        found.push((slot, (DERIVE, self.sym_text(t.aux[n0]), helpers, fn_name)));
                    }
                }
            }
            found
        };
        let n_chunks = n.div_ceil(DECL_SCAN_CHUNK);
        let chunks = self.par_map_blocks(n_chunks, 1, if n_chunks >= 4 { 256 } else { 0 }, |c| {
            let lo = c * DECL_SCAN_CHUNK;
            scan_range(lo, (lo + DECL_SCAN_CHUNK).min(n))
        });
        let mut per_crate: Vec<Vec<PmFnRec>> = vec![vec![]; krates.len()];
        for chunk in chunks {
            for (slot, rec) in chunk {
                per_crate[slot as usize].push(rec);
            }
        }
        per_crate
    }

    /// Gives each crate of `krates` (expander crate ids of the proc-macro crates of a host build) its
    /// `__concorde_proc_macros` (after the item rounds, before the bodies). Returns the macros as the host lists them
    /// (`(position in krates, macro)`, numbered in that order): the program's build can start from them while the host
    /// is still being built.
    pub fn expand_proc_macro_decls(
        &mut self,
        syn: &mut dyn FragParser,
        krates: &[u16],
    ) -> Result<Vec<(u32, PmDecl)>, String> {
        if krates.is_empty() {
            return Ok(vec![]);
        }
        let mut crate_meta: Vec<(u32, u16)> = Vec::with_capacity(krates.len());
        for &krate in krates {
            let root = self.crates.get(krate as usize).ok_or("proc-macro crate not loaded")?.root;
            let pm_crate = self.crates[krate as usize]
                .deps
                .iter()
                .find(|d| d.0 == "proc_macro")
                .map(|d| d.1)
                .ok_or("the proc_macro crate is not loaded")?;
            crate_meta.push((root, pm_crate));
        }
        let mut find = |s: &str| self.syms.find(&self.src, s.as_bytes()).unwrap_or(NO_NODE);
        let names = [find("proc_macro"), find("proc_macro_attribute"), find("proc_macro_derive")];
        let per_crate = self.pm_root_fns_all(krates, names);
        let mut decls = vec![];
        let mut texts: Vec<String> = Vec::with_capacity(krates.len());
        let mut ctxs: Vec<u32> = Vec::with_capacity(krates.len());
        let c = PM_CRATE;
        for (j, fns) in per_crate.iter().enumerate() {
            for (kind, name, attrs, _) in fns {
                let index = decls.len() as u32;
                decls.push((j as u32, PmDecl { name: name.clone(), kind: *kind, index, attrs: attrs.clone() }));
            }
            let mut text = format!(
                "#[doc(hidden)] pub fn __concorde_proc_macros(f: &mut dyn FnMut(u8, &'static str, &'static [&'static \
                 str], {c}::bridge::client::Client)) {{\n"
            );
            for (kind, name, helpers, path) in fns {
                let attrs: Vec<String> = helpers.iter().map(|h| format!("{h:?}")).collect();
                let expand = if *kind == ATTR { "expand2" } else { "expand1" };
                // The helper list as a `static` (a promoted `&[..]` is a stack temporary in the lowering for now, and
                // the host keeps the list).
                text.push_str(&format!(
                    "    {{ static A: [&str; {}] = [{}]; let a: &'static [&'static str] = &A; f({kind}u8, {name:?}, a, \
                     {c}::bridge::client::Client::{expand}(crate::{path})); }}\n",
                    attrs.len(),
                    attrs.join(", ")
                ));
            }
            text.push_str("}\n");
            let (root, pm_crate) = crate_meta[j];
            ctxs.push(self.crate_ctx(pm_crate, root));
            texts.push(text);
        }
        let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let ranges = self.add_synth_batch(&text_refs, &ctxs)?;
        let batch_lo = ranges[0].0;
        let batch_hi = ranges.last().unwrap().1;
        let marker = self.syms.find(&self.src, PM_CRATE.as_bytes());
        for i in batch_lo..batch_hi {
            if self.toks.kind[i] == kind::IDENT && Some(self.toks.aux[i]) == marker {
                self.toks.aux[i] = DOLLAR_CRATE;
            }
        }
        let roots: Vec<u32> = crate_meta.iter().map(|&(r, _)| r).collect();
        self.pm_link_synth_roots(syn, "proc-macro declarations", &roots, &ranges, &ctxs)?;
        Ok(decls)
    }
}
