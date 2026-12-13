//! The macro host's build: each proc-macro crate gets `__concorde_proc_macros`, which hands the host every
//! `#[proc_macro]`, `#[proc_macro_attribute]` and `#[proc_macro_derive(Name, attributes(..))]` fn of its root module
//! (after `cfg` and `cfg_attr`, as rustc's proc-macro harness collects them) with its kind, name, helper attributes and
//! `proc_macro::bridge::client::Client`. Like the test harness it is one expansion of the crate's root `FILE` node,
//! `$crate` tokens naming `proc_macro`.

use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::builtins::split_commas;
use crate::driver::{Exp, Expander, SyntaxError};
use crate::parse::FragParser;
use crate::tok::*;

/// Marker identifier of the generated text, made `$crate` of `proc_macro` after lexing.
const PM_CRATE: &str = "__concorde_proc_macro_crate";

impl Expander {
    /// The macros of crate `krate`'s root module: `(kind, name, helper attributes, path of the fn)`.
    fn pm_root_fns(&self, krate: u16, names: [u32; 3]) -> Vec<(u8, String, Vec<String>, String)> {
        let [bang, attr, derive] = names;
        let t = &self.toks;
        let a = &self.arena;
        let mut out = vec![];
        for item in 0..a.len() {
            if a.kind(item) != k::FN || self.dead[item] != 0 || self.crate_of(item as u32) != krate {
                continue;
            }
            if self.module_of(item as u32).is_none_or(|m| !m.is_empty()) {
                continue;
            }
            for (name, lo, hi) in self.item_attrs(item) {
                let fn_name = self.ident_text(a.payload[item], self.crates[krate as usize].edition);
                if (name == bang || name == attr) && hi == lo + 1 {
                    let kind = if name == bang { BANG } else { ATTR };
                    out.push((kind, self.sym_text(a.payload[item]), vec![], fn_name));
                } else if name == derive && lo + 1 < hi && kind::is_open(t.kind[lo + 1]) {
                    let parts = split_commas(t, lo + 2, hi - 1);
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
                    out.push((DERIVE, self.sym_text(t.aux[n0]), helpers, fn_name));
                }
            }
        }
        out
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
        let mut decls = vec![];
        for (j, &krate) in krates.iter().enumerate() {
            let root = self.crates.get(krate as usize).ok_or("proc-macro crate not loaded")?.root;
            let pm_crate = self.crates[krate as usize]
                .deps
                .iter()
                .find(|d| d.0 == "proc_macro")
                .map(|d| d.1)
                .ok_or("the proc_macro crate is not loaded")?;
            let mut find = |s: &str| self.syms.find(&self.src, s.as_bytes()).unwrap_or(NO_NODE);
            let names = [find("proc_macro"), find("proc_macro_attribute"), find("proc_macro_derive")];
            let fns = self.pm_root_fns(krate, names);
            for (kind, name, attrs, _) in &fns {
                let index = decls.len() as u32;
                decls.push((j as u32, PmDecl { name: name.clone(), kind: *kind, index, attrs: attrs.clone() }));
            }
            let c = PM_CRATE;
            let mut text = format!(
                "#[doc(hidden)] pub fn __concorde_proc_macros(f: &mut dyn FnMut(u8, &'static str, &'static [&'static \
                 str], {c}::bridge::client::Client)) {{\n"
            );
            for (kind, name, helpers, path) in &fns {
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
            let ctx = self.crate_ctx(pm_crate, root);
            let (lo, hi) = self.add_synth_batch(&[text.as_str()], &[ctx])?[0];
            let marker = self.syms.find(&self.src, PM_CRATE.as_bytes());
            for i in lo..hi {
                if self.toks.kind[i] == kind::IDENT && Some(self.toks.aux[i]) == marker {
                    self.toks.aux[i] = DOLLAR_CRATE;
                }
            }
            let parsed = syn.parse_items(&self.toks, lo, hi, &[lo as u32])?;
            for e in &parsed.errors {
                let token = e.token + lo as u32;
                let message = format!("proc-macro declarations: {}", e.message);
                self.syntax_errors.push(SyntaxError { token, call: NO_NODE, message });
            }
            let base = self.append_parsed(parsed.arena.seg(), lo as u32, root);
            let out_root = if self.arena.len() > base { base as u32 } else { NO_NODE };
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp {
                node: root,
                macro_id: NO_NODE,
                lo: lo as u32,
                hi: hi as u32,
                root: out_root,
                arm: 0,
                ctx_base: ctx,
                args: (0, 0),
            });
            self.exp_of.insert(root, idx);
            self.kill_scan(vec![(base, self.arena.len())]);
        }
        Ok(decls)
    }
}
