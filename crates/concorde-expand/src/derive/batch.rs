//! Derives of a whole round at once: the text of every derived impl is generated on all cores (it only reads the
//! tree), the texts are lexed in *one* call (a call has a fixed cost of tens of microseconds), and the tokens get
//! their hygiene context. Method bodies are left out (`{ __concorde_body }`, one marker token between the braces) and
//! generated again from the item when someone asks for them (`Expander::materialize_bodies`).

use super::impls::{self, Bd, BodyMode};
use super::*;
use crate::driver::{Diag, Out};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The text generated for one item.
pub(crate) struct Gen {
    pub text: String,
    /// For each marker in the text, in order: the index of its derive in the item's derive list.
    pub bodies: Vec<u32>,
}

type GenSlot = Mutex<Option<Result<Option<Gen>, String>>>;

/// Text of the derived impls of `item` (`None`: no derive on it).
pub(crate) fn generate(ex: &Expander, item: u32, mode: BodyMode) -> Result<Option<Gen>, String> {
    let list = derive_list(ex, item as usize);
    if list.is_empty() {
        return Ok(None);
    }
    let info = item_info(ex, item as usize);
    let has_copy = list.iter().any(|(n, _)| n == "Copy");
    let mut text = String::new();
    let mut bodies = vec![];
    // Custom derives (proc macros, the derive rules of a `macro_rules!`) are not builtins: their outputs follow
    // (`driver/attrs.rs`).
    let custom: Vec<u32> = ex.custom_derives_of(item as usize).iter().map(|x| x.0).collect();
    for (k, (name, is_const)) in list.iter().enumerate() {
        if custom.contains(&(k as u32)) {
            continue;
        }
        let mut bd = Bd::new(mode);
        match impls::derive(&info, name, *is_const, has_copy, &mut bd) {
            Some(s) => text.push_str(&s),
            None => return Err(format!("cannot find derive macro `{name}` in this scope")),
        }
        debug_assert!(bd.n <= 1);
        if mode == BodyMode::Marker && bd.n > 0 {
            bodies.push(k as u32);
        }
    }
    Ok(Some(Gen { text, bodies }))
}

impl Expander {
    /// Expands the derives of `items` (queued items, none dead), appending one output per item that has any.
    pub(crate) fn derives_on_cpu(&mut self, items: &[u32], outs: &mut Vec<Out>) -> usize {
        let mode = if self.opts.defer_bodies { BodyMode::Marker } else { BodyMode::Eager };
        let n = items.len();
        let slots: Vec<GenSlot> = (0..n).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        {
            let ex = &*self;
            let work = |_id: usize| {
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= n {
                        break;
                    }
                    *slots[j].lock().unwrap() = Some(generate(ex, items[j], mode));
                }
            };
            self.par(n, &work);
        }
        let mut failed = 0;
        let mut texts: Vec<String> = vec![];
        let mut who: Vec<(u32, Vec<u32>)> = vec![];
        for (j, slot) in slots.into_iter().enumerate() {
            match slot.into_inner().unwrap().unwrap() {
                Ok(Some(g)) => {
                    texts.push(g.text);
                    who.push((items[j], g.bodies));
                }
                Ok(None) => {}
                Err(msg) => {
                    self.diags.push(Diag { node: items[j], msg });
                    failed += 1;
                }
            }
        }
        if texts.is_empty() {
            return failed;
        }
        // The derive macros are builtins defined in core; their crate is the one `$crate` means.
        let macro_id = self.macros.iter().position(|m| m.builtin == BI_CLONE).unwrap_or(0) as u32;
        let ctxs: Vec<u32> = who
            .iter()
            .map(|&(item, _)| {
                let call_tok = self.arena.tok_lo[item as usize];
                let call_ctx = self.toks.ctx[call_tok as usize];
                self.hyg.begin(macro_id, crate::hygiene::TRANSP_SEMI, &[0], call_tok, call_ctx).1
            })
            .collect();
        let refs: Vec<&str> = texts.iter().map(|t| t.as_str()).collect();
        let ranges = match self.add_synth_batch(&refs, &ctxs) {
            Ok(r) => r,
            Err(msg) => {
                for &(item, _) in &who {
                    self.diags.push(Diag { node: item, msg: msg.clone() });
                }
                return failed + who.len();
            }
        };
        self.fix_derive_tokens(ranges[0].0, ranges[ranges.len() - 1].1);
        let marker = self.syms.find(&self.src, b"__concorde_body");
        for (j, &(item, ref bodies)) in who.iter().enumerate() {
            let (lo, hi) = ranges[j];
            self.mark_derive_edition(item, lo, hi);
            let mut o = Out::new(lo as u32, hi as u32, item, NONE, 0, ctxs[j], (0, 0));
            if !bodies.is_empty() {
                let mut k = 0;
                for q in lo..hi {
                    if self.toks.kind[q] == kind::IDENT && Some(self.toks.aux[q]) == marker && q > lo {
                        o.derive_defers.push((q as u32 - 1, bodies[k]));
                        k += 1;
                    }
                }
                debug_assert_eq!(k, bodies.len());
            }
            outs.push(o);
        }
        failed
    }

    /// Derive output `lo..hi` of `item` is lexed in the edition of `item`'s crate (`concorde_lex::mark_edition`): a
    /// 2015 field named `try` or `dyn` stays an identifier, as the user's token it comes from is one.
    pub(crate) fn mark_derive_edition(&mut self, item: u32, lo: usize, hi: usize) {
        let ed = self.crates.get(self.crate_of(item) as usize).map_or(2024, |c| c.edition);
        let t = &mut self.toks;
        concorde_lex::mark_edition(&t.kind[lo..hi], &mut t.flags[lo..hi], &t.aux[lo..hi], ed);
    }

    /// `__concorde_crate` in derive text is `$crate`.
    pub(crate) fn fix_derive_tokens(&mut self, lo: usize, hi: usize) {
        let crate_sym = self.syms.find(&self.src, b"__concorde_crate");
        for i in lo..hi {
            if self.toks.kind[i] == kind::IDENT && Some(self.toks.aux[i]) == crate_sym {
                self.toks.aux[i] = DOLLAR_CRATE;
            }
        }
    }

    /// The `{ body }` tokens of the derive `list_idx` of `item`, generated again (appended to the token buffer with
    /// the context of the expansion `ctx`).
    pub(crate) fn derive_body_tokens(&mut self, item: u32, list_idx: u32, ctx: u32) -> Result<(usize, usize), String> {
        let text = self.derive_body_text(item, list_idx)?;
        let r = self.add_synth_batch(&[text.as_str()], &[ctx])?[0];
        self.fix_derive_tokens(r.0, r.1);
        self.mark_derive_edition(item, r.0, r.1);
        Ok(r)
    }

    /// The text of the `{ body }` of the derive `list_idx` of `item`.
    pub(crate) fn derive_body_text(&self, item: u32, list_idx: u32) -> Result<String, String> {
        self.derive_body_texts(item, &[list_idx]).pop().expect("one text")
    }

    /// The texts of the `{ body }` of the derives `list_idxs` of `item`, which is looked at once for all of them
    /// (read-only, so many items can be done at once).
    pub(crate) fn derive_body_texts(&self, item: u32, list_idxs: &[u32]) -> Vec<Result<String, String>> {
        let list = derive_list(self, item as usize);
        let info = item_info(self, item as usize);
        let has_copy = list.iter().any(|(n, _)| n == "Copy");
        let text = |list_idx: u32| -> Result<String, String> {
            let (name, is_const) = list.get(list_idx as usize).cloned().ok_or("derive list changed")?;
            let mut bd = Bd::new(BodyMode::Only);
            impls::derive(&info, &name, is_const, has_copy, &mut bd).ok_or("derive disappeared")?;
            Ok(bd.captured.ok_or("derive has no body")?)
        };
        list_idxs.iter().map(|&i| text(i)).collect()
    }
}
