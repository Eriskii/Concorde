//! Derives of a whole round at once: the text of every derived impl is generated on all cores (it only reads the
//! tree), the texts are lexed in *one* call (a call has a fixed cost of tens of microseconds), and the tokens get
//! their hygiene context. Method bodies are left out (`{ __concorde_body }`, one marker token between the braces) and
//! generated again from the item when someone asks for them (`Expander::materialize_bodies`).

use super::impls::{self, Bd, BodyMode};
use super::*;
use crate::driver::jobs::SyncSlotPtr;
use crate::driver::{Diag, Out};

/// The text generated for one item.
pub(crate) struct Gen {
    pub text: String,
    /// For each marker in the text, in order: the index of its derive in the item's derive list.
    pub bodies: Vec<u32>,
}

type GenSlot = Option<Result<Option<Gen>, String>>;

/// Text of the derived impls of `item` (`None`: no derive on it), skipping indices in `custom` (which were already
/// classified by `custom_derives_of_with`).
pub(crate) fn generate_with_custom(
    ex: &Expander,
    item: u32,
    defer_bodies: bool,
    custom: &[u32],
) -> Result<Option<Gen>, String> {
    let mode = if defer_bodies { BodyMode::Marker } else { BodyMode::Eager };
    let list = derive_list(ex, item as usize);
    if list.is_empty() {
        return Ok(None);
    }
    // Fast path: if every derive on `item` is custom (e.g. `#[derive(Component, Reflect)]`), skip `item_info`.
    if (0..list.len() as u32).all(|k| custom.contains(&k)) {
        return Ok(Some(Gen { text: String::new(), bodies: vec![] }));
    }
    let info = item_info(ex, item as usize);
    let has_copy = list.iter().any(|(n, _)| n == "Copy");
    let mut text = String::new();
    let mut bodies = vec![];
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

/// Text of the derived impls of `item` (`None`: no derive on it).
pub(crate) fn generate(ex: &Expander, item: u32, mode: BodyMode) -> Result<Option<Gen>, String> {
    let custom: Vec<u32> = ex.custom_derives_of(item as usize).iter().map(|x| x.0).collect();
    generate_with_custom(ex, item, mode == BodyMode::Marker, &custom)
}

impl Expander {
    /// Macro id of the `Clone` builtin derive (whose crate `$crate` refers to in builtin derive outputs).
    pub(crate) fn bi_clone_macro(&self) -> u32 {
        self.macros.iter().position(|m| m.builtin == BI_CLONE).unwrap_or(0) as u32
    }

    /// Expands the derives of `items` (queued items, none dead), appending one output per item that has any.
    pub(crate) fn derives_on_cpu(&mut self, items: &[u32], outs: &mut Vec<Out>) -> usize {
        let mode = if self.opts.defer_bodies { BodyMode::Marker } else { BodyMode::Eager };
        let n = items.len();
        let mut slots: Vec<GenSlot> = (0..n).map(|_| None).collect();
        let slot_ptr = SyncSlotPtr::new(slots.as_mut_ptr());
        self.par_each(n, n, |j| {
            let g = generate(self, items[j], mode);
            // SAFETY: index `j` is claimed once and exclusively owns `slots[j]`.
            unsafe { slot_ptr.write(j, Some(g)) };
        });
        let mut failed = 0;
        let mut texts: Vec<String> = vec![];
        let mut who: Vec<(u32, Vec<u32>)> = vec![];
        for (j, slot) in slots.into_iter().enumerate() {
            match slot.unwrap() {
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
        let macro_id = self.bi_clone_macro();
        let ctxs: Vec<u32> = who
            .iter()
            .map(|&(item, _)| {
                let call_tok = self.arena.tok_lo[item as usize];
                let call_ctx = self.toks.ctx[call_tok as usize];
                self.hyg.begin(macro_id, crate::hygiene::TRANSP_SEMI, &[0], call_tok, call_ctx).1
            })
            .collect();
        let refs: Vec<&str> = texts.iter().map(|t| t.as_str()).collect();
        let (lex_out, base, map) = match self.lex_synth_batch(&refs) {
            Ok(r) => r,
            Err(msg) => {
                for &(item, _) in &who {
                    self.diags.push(Diag { node: item, msg: msg.clone() });
                }
                return failed + who.len();
            }
        };
        let crate_sym = self.syms.find(&self.src, b"__concorde_crate");
        let marker = self.syms.find(&self.src, b"__concorde_body");
        let n_tok = lex_out.token_count();
        let first = self.toks.len();
        let editions: Vec<u16> = who
            .iter()
            .map(|&(item, _)| self.crates.get(self.crate_of(item) as usize).map_or(2024, |c| c.edition))
            .collect();
        let mut defers_per: Vec<Vec<(u32, u32)>> = vec![Vec::new(); who.len()];
        let defers_ptr = SyncSlotPtr::new(defers_per.as_mut_ptr());
        let pool = self.pool;
        let (_, cols) = crate::plan::Cols::spare_with_src(&mut self.toks, n_tok);
        let (okind, oflags, olo, ohi, oaux, fts) = (
            lex_out.kind(),
            lex_out.flags(),
            lex_out.lo(),
            lex_out.hi(),
            lex_out.aux(),
            &lex_out.file_token_start,
        );
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        const WRITE_BLK: usize = 32;
        let n_items = who.len();
        let n_blks = n_items.div_ceil(WRITE_BLK);
        let weight = if n_tok >= 8192 { n_items } else { 0 };
        Self::par_each_on(pool, n_blks, weight, |blk| {
            let j_lo = blk * WRITE_BLK;
            let j_hi = (j_lo + WRITE_BLK).min(n_items);
            for j in j_lo..j_hi {
                let (t0, t1) = (fts[j] as usize, fts[j + 1] as usize);
                if t0 == t1 {
                    continue;
                }
                let ctx = ctxs[j];
                let ed = editions[j];
                let bodies = &who[j].1;
                // SAFETY: item `j` owns `t0..t1` of `cols` and slot `j` of `defers_per`.
                unsafe {
                    cols.kind.slice_mut(t0, t1).copy_from_slice(&okind[t0..t1]);
                    let dflags = cols.flags.slice_mut(t0, t1);
                    dflags.copy_from_slice(&oflags[t0..t1]);
                    cols.ctx.slice_mut(t0, t1).fill(ctx);
                    for (dst, &v) in cols.lo.slice_mut(t0, t1).iter_mut().zip(&olo[t0..t1]) {
                        *dst = v + base;
                    }
                    for (dst, &v) in cols.hi.slice_mut(t0, t1).iter_mut().zip(&ohi[t0..t1]) {
                        *dst = v + base;
                    }
                    let daux = cols.aux.slice_mut(t0, t1);
                    if !bodies.is_empty()
                        && let Some(mk) = marker
                    {
                        let mut k = 0usize;
                        let mut dv = Vec::with_capacity(bodies.len());
                        for (off, ((&kd, &a), dst)) in
                            okind[t0..t1].iter().zip(&oaux[t0..t1]).zip(daux.iter_mut()).enumerate()
                        {
                            let mapped = if is_sym(kd, a) { map[a as usize] } else { a };
                            let final_a = if kd == kind::IDENT && Some(mapped) == crate_sym {
                                DOLLAR_CRATE
                            } else {
                                mapped
                            };
                            *dst = final_a;
                            if final_a == mk && off > 0 && kd == kind::IDENT {
                                dv.push(((first + t0 + off) as u32 - 1, bodies[k]));
                                k += 1;
                            }
                        }
                        debug_assert_eq!(k, bodies.len());
                        defers_ptr.write(j, dv);
                    } else {
                        for ((&kd, &a), dst) in okind[t0..t1].iter().zip(&oaux[t0..t1]).zip(daux.iter_mut()) {
                            let mapped = if is_sym(kd, a) { map[a as usize] } else { a };
                            *dst = if kd == kind::IDENT && Some(mapped) == crate_sym { DOLLAR_CRATE } else { mapped };
                        }
                    }
                    concorde_lex::mark_edition(&okind[t0..t1], dflags, daux, ed);
                }
            }
        });
        // SAFETY: every token in `first..first + n_tok` was written above.
        unsafe { self.toks.set_len(first + n_tok) };
        outs.reserve(n_items);
        for (j, ((item, _), defers)) in who.into_iter().zip(defers_per).enumerate() {
            let (lo, hi) = (first + fts[j] as usize, first + fts[j + 1] as usize);
            let mut o = Out::new(lo as u32, hi as u32, item, NONE, 0, ctxs[j], (0, 0));
            o.derive_defers = defers;
            outs.push(o);
        }
        if n_tok >= 16_384 {
            self.push_bg_drop(std::thread::spawn(move || drop((lex_out, texts))));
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
        let Some(crate_sym) = self.syms.find(&self.src, b"__concorde_crate") else { return };
        let kind = &self.toks.kind[lo..hi];
        let aux = &mut self.toks.aux[lo..hi];
        for (k, a) in kind.iter().zip(aux.iter_mut()) {
            if *a == crate_sym && *k == kind::IDENT {
                *a = DOLLAR_CRATE;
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
