//! Derives of a whole round at once: the text of every derived impl is generated on all cores (it only reads the
//! tree), the texts are lexed in *one* call (a call has a fixed cost of tens of microseconds), and the tokens get
//! their hygiene context. Method bodies are left out (`{ __concorde_body }`, one marker token between the braces) and
//! generated again from the item when someone asks for them (`Expander::materialize_bodies`).

use super::impls::{self, Bd, BodyMode};
use super::*;
use crate::driver::jobs::SyncSlotPtr;
use crate::driver::{Diag, Out};
use std::borrow::Cow;

/// The text generated for one item.
pub(crate) struct Gen {
    pub text: String,
    /// For each marker in the text, in order: the index of its derive in the item's derive list.
    pub bodies: Vec<u32>,
    pub crate_marker: Cow<'static, str>,
    pub body_marker: Cow<'static, str>,
}

/// One item's generated and lexed derive impls, ready to commit into `Expander::{src, syms, toks}`.
struct LexedGen {
    text: Vec<u8>,
    bodies: Vec<u32>,
    crate_marker: Cow<'static, str>,
    body_marker: Cow<'static, str>,
    kind: Vec<u8>,
    flags: Vec<u8>,
    lo: Vec<u32>,
    hi: Vec<u32>,
    aux: Vec<u32>,
    /// `(lo, len)` in `text` of dynamic symbols not yet in `Expander::syms`, in exact first-occurrence order.
    unknown_spans: Vec<(u32, u32)>,
}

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
        return Ok(Some(Gen {
            text: String::new(),
            bodies: vec![],
            crate_marker: Cow::Borrowed(DEFAULT_CRATE_MARKER),
            body_marker: Cow::Borrowed(DEFAULT_BODY_MARKER),
        }));
    }
    let need_from = list.iter().enumerate().any(|(k, (n, _))| n == "From" && !custom.contains(&(k as u32)));
    let need_default = list.iter().enumerate().any(|(k, (n, _))| n == "Default" && !custom.contains(&(k as u32)));
    let need = ItemInfoNeed {
        header_clauses: true,
        variants: mode == BodyMode::Eager || need_from,
        field_tys: need_from,
        field_defaults: mode == BodyMode::Eager && need_default,
        check_enum_default: need_default,
    };
    let info = item_info_with(ex, item as usize, need);
    let crate_marker = info.fresh_marker(DEFAULT_CRATE_MARKER);
    let body_marker = info.fresh_marker(DEFAULT_BODY_MARKER);
    let has_copy = list.iter().any(|(n, _)| n == "Copy");
    let mut text = String::new();
    let mut bodies = vec![];
    for (k, (name, is_const)) in list.iter().enumerate() {
        if custom.contains(&(k as u32)) {
            continue;
        }
        let mut bd = Bd::new(mode, crate_marker.clone(), body_marker.clone());
        match impls::derive(&info, name, *is_const, has_copy, &mut bd) {
            Some(s) => text.push_str(&s),
            None => return Err(format!("cannot find derive macro `{name}` in this scope")),
        }
        debug_assert!(bd.n <= 1);
        if mode == BodyMode::Marker && bd.n > 0 {
            bodies.push(k as u32);
        }
    }
    Ok(Some(Gen { text, bodies, crate_marker, body_marker }))
}

impl Expander {
    /// Macro id of the `Clone` builtin derive (whose crate `$crate` refers to in builtin derive outputs).
    pub(crate) fn bi_clone_macro(&self) -> u32 {
        self.macros.iter().position(|m| m.builtin == BI_CLONE).unwrap_or(0) as u32
    }

    /// Expands the derives of `items` (queued builtin-only items from `classify_derives`, none dead), skipping
    /// redundant `custom_derives_of` checks when `known_builtin_only` is true.
    pub(crate) fn derives_on_cpu(&mut self, items: &[u32], outs: &mut Vec<Out>) -> usize {
        self.derives_on_cpu_inner(items, outs, false)
    }

    /// Fast path of `derives_on_cpu` for items already proven builtin-only by `classify_derives`.
    pub(crate) fn derives_on_cpu_builtin_only(&mut self, items: &[u32], outs: &mut Vec<Out>) -> usize {
        self.derives_on_cpu_inner(items, outs, true)
    }

    fn derives_on_cpu_inner(&mut self, items: &[u32], outs: &mut Vec<Out>, known_builtin_only: bool) -> usize {
        use concorde_lex::cpu::stream::{LOCAL_TAG, TokenOut, Worker as LexWorker, lex_file_into};
        use concorde_lex::sym::FIRST_DYNAMIC;
        let defer = self.opts.defer_bodies;
        let has_custom = !known_builtin_only && self.any_derive_names();
        let n = items.len();
        if n == 0 {
            return 0;
        }
        self.syms.prepare(&self.src);
        let is_sym = |k: u8, a: u32| k == kind::IDENT || k == kind::LIFETIME || (kind::is_lit(k) && a != NO_SYM);
        struct WorkerLex {
            w: LexWorker,
            map: Vec<u32>,
            cap: usize,
            tk: Vec<u8>,
            tf: Vec<u8>,
            tl: Vec<u32>,
            th: Vec<u32>,
            ta: Vec<u32>,
        }
        impl WorkerLex {
            fn new() -> Self {
                Self {
                    w: LexWorker::new(),
                    map: Vec::new(),
                    cap: 0,
                    tk: Vec::new(),
                    tf: Vec::new(),
                    tl: Vec::new(),
                    th: Vec::new(),
                    ta: Vec::new(),
                }
            }
            fn ensure_cap(&mut self, cap: usize) {
                if cap > self.cap {
                    self.tk.reserve(cap - self.tk.len());
                    self.tf.reserve(cap - self.tf.len());
                    self.tl.reserve(cap - self.tl.len());
                    self.th.reserve(cap - self.th.len());
                    self.ta.reserve(cap - self.ta.len());
                    self.cap = cap;
                }
            }
        }
        let slots: Vec<Result<Option<LexedGen>, String>> = self.par_map_blocks_with(
            n,
            16,
            n,
            WorkerLex::new,
            |st, j| {
                let custom: Vec<u32> = if has_custom {
                    self.custom_derives_of(items[j] as usize).iter().map(|x| x.0).collect()
                } else {
                    Vec::new()
                };
                let Some(g) = generate_with_custom(self, items[j], defer, &custom)? else {
                    return Ok(None);
                };
                let bytes = g.text.into_bytes();
                if bytes.is_empty() {
                    return Ok(Some(LexedGen {
                        text: bytes,
                        bodies: g.bodies,
                        crate_marker: g.crate_marker,
                        body_marker: g.body_marker,
                        kind: Vec::new(),
                        flags: Vec::new(),
                        lo: Vec::new(),
                        hi: Vec::new(),
                        aux: Vec::new(),
                        unknown_spans: Vec::new(),
                    }));
                }
                let cap = bytes.len() + 1;
                st.ensure_cap(cap);
                st.w.tab.init_small();
                let mut out = TokenOut {
                    kind: st.tk.as_mut_ptr(),
                    flags: st.tf.as_mut_ptr(),
                    lo: st.tl.as_mut_ptr(),
                    hi: st.th.as_mut_ptr(),
                    aux: st.ta.as_mut_ptr(),
                    n: 0,
                };
                let nt = lex_file_into(&mut st.w, &bytes, 0, bytes.len(), &mut out);
                // SAFETY: `lex_file_into` initialized `0..nt` in each scratch buffer (`nt <= cap <= capacity`).
                unsafe {
                    st.tk.set_len(nt);
                    st.tf.set_len(nt);
                    st.tl.set_len(nt);
                    st.th.set_len(nt);
                    st.ta.set_len(nt);
                }
                let ns = st.w.tab.keys.len();
                if st.map.len() < ns {
                    st.map.resize(ns, 0);
                }
                let mut unknown_spans = Vec::new();
                for (id, key) in st.w.tab.keys.iter().enumerate().skip(FIRST_DYNAMIC as usize) {
                    let s = &bytes[key.lo as usize..(key.lo + key.len) as usize];
                    st.map[id] = match self.syms.peek(&self.src, s) {
                        Some(gid) => gid,
                        None => {
                            let idx = unknown_spans.len() as u32;
                            unknown_spans.push((key.lo, key.len));
                            LOCAL_TAG | idx
                        }
                    };
                }
                for (&kd, a) in st.tk[..nt].iter().zip(&mut st.ta[..nt]) {
                    if is_sym(kd, *a) && (*a & LOCAL_TAG) != 0 {
                        *a = st.map[(*a & !LOCAL_TAG) as usize];
                    }
                }
                let kind = st.tk[..nt].to_vec();
                let flags = st.tf[..nt].to_vec();
                let lo = st.tl[..nt].to_vec();
                let hi = st.th[..nt].to_vec();
                let aux = st.ta[..nt].to_vec();
                st.tk.clear();
                st.tf.clear();
                st.tl.clear();
                st.th.clear();
                st.ta.clear();
                Ok(Some(LexedGen {
                    text: bytes,
                    bodies: g.bodies,
                    crate_marker: g.crate_marker,
                    body_marker: g.body_marker,
                    kind,
                    flags,
                    lo,
                    hi,
                    aux,
                    unknown_spans,
                }))
            },
        );
        let mut failed = 0;
        let mut who: Vec<(u32, LexedGen)> = Vec::with_capacity(n);
        let mut total_bytes = 0usize;
        let mut n_tok = 0usize;
        for (j, slot) in slots.into_iter().enumerate() {
            match slot {
                Ok(Some(lg)) => {
                    total_bytes += lg.text.len();
                    n_tok += lg.kind.len();
                    who.push((items[j], lg));
                }
                Ok(None) => {}
                Err(msg) => {
                    self.diags.push(Diag { node: items[j], msg });
                    failed += 1;
                }
            }
        }
        if who.is_empty() {
            return failed;
        }
        let n_items = who.len();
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
        // Append all generated texts to `self.src.ext` first (matching `lex_synth_batch`'s `src.add(&bytes)` order),
        // then intern any genuinely new symbols in exact item/first-occurrence order.
        let base = (EXT_BASE as usize + self.src.ext.len()) as u32;
        self.src.ext.reserve(total_bytes);
        let mut byte_off = Vec::with_capacity(n_items);
        let mut tok_off = Vec::with_capacity(n_items + 1);
        let mut cur_tok = 0usize;
        tok_off.push(0usize);
        for (_, lg) in &who {
            byte_off.push(base + (self.src.ext.len() - (base - EXT_BASE) as usize) as u32);
            self.src.ext.extend_from_slice(&lg.text);
            cur_tok += lg.kind.len();
            tok_off.push(cur_tok);
        }
        let mut unk_maps: Vec<Vec<u32>> = Vec::with_capacity(n_items);
        for (_, lg) in &who {
            if lg.unknown_spans.is_empty() {
                unk_maps.push(Vec::new());
            } else {
                let mut m = Vec::with_capacity(lg.unknown_spans.len());
                for &(lo, len) in &lg.unknown_spans {
                    let s = &lg.text[lo as usize..(lo + len) as usize];
                    m.push(self.syms.intern(&mut self.src, s));
                }
                unk_maps.push(m);
            }
        }
        let default_crate_sym = self.syms.find(&self.src, DEFAULT_CRATE_MARKER.as_bytes());
        let default_body_sym = self.syms.find(&self.src, DEFAULT_BODY_MARKER.as_bytes());
        let marker_syms: Vec<(Option<u32>, Option<u32>)> = who
            .iter()
            .map(|(_, lg)| {
                let cs = if lg.crate_marker == DEFAULT_CRATE_MARKER {
                    default_crate_sym
                } else {
                    self.syms.find(&self.src, lg.crate_marker.as_bytes())
                };
                let bs = if lg.body_marker == DEFAULT_BODY_MARKER {
                    default_body_sym
                } else {
                    self.syms.find(&self.src, lg.body_marker.as_bytes())
                };
                (cs, bs)
            })
            .collect();
        let first = self.toks.len();
        let editions: Vec<u16> = who
            .iter()
            .map(|&(item, _)| self.crates.get(self.crate_of(item) as usize).map_or(2024, |c| c.edition))
            .collect();
        let mut defers_per: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_items];
        let defers_ptr = SyncSlotPtr::new(defers_per.as_mut_ptr());
        let pool = self.pool;
        let (_, cols) = crate::plan::Cols::spare_with_src(&mut self.toks, n_tok);
        const WRITE_BLK: usize = 32;
        let n_blks = n_items.div_ceil(WRITE_BLK);
        let weight = if n_tok >= 8192 { n_items } else { 0 };
        Self::par_each_on(pool, n_blks, weight, |blk| {
            let j_lo = blk * WRITE_BLK;
            let j_hi = (j_lo + WRITE_BLK).min(n_items);
            for j in j_lo..j_hi {
                let (t0, t1) = (tok_off[j], tok_off[j + 1]);
                if t0 == t1 {
                    continue;
                }
                let lg = &who[j].1;
                let ctx = ctxs[j];
                let ed = editions[j];
                let boff = byte_off[j];
                let umap = &unk_maps[j];
                let bodies = &lg.bodies;
                // SAFETY: item `j` owns `t0..t1` of `cols` and slot `j` of `defers_per`.
                unsafe {
                    cols.kind.slice_mut(t0, t1).copy_from_slice(&lg.kind);
                    let dflags = cols.flags.slice_mut(t0, t1);
                    dflags.copy_from_slice(&lg.flags);
                    cols.ctx.slice_mut(t0, t1).fill(ctx);
                    for (dst, &v) in cols.lo.slice_mut(t0, t1).iter_mut().zip(&lg.lo) {
                        *dst = v + boff;
                    }
                    for (dst, &v) in cols.hi.slice_mut(t0, t1).iter_mut().zip(&lg.hi) {
                        *dst = v + boff;
                    }
                    let (crate_sym, marker) = marker_syms[j];
                    let daux = cols.aux.slice_mut(t0, t1);
                    let mk = (!bodies.is_empty()).then_some(marker).flatten();
                    let mut k = 0usize;
                    let mut dv = mk.map(|_| Vec::with_capacity(bodies.len()));
                    let n_lg = lg.kind.len();
                    for (off, ((&kd, &a), dst)) in lg.kind.iter().zip(&lg.aux).zip(daux.iter_mut()).enumerate() {
                        let mapped = if is_sym(kd, a) && (a & LOCAL_TAG) != 0 {
                            umap[(a & !LOCAL_TAG) as usize]
                        } else {
                            a
                        };
                        let final_a = if kd == kind::IDENT && Some(mapped) == crate_sym { DOLLAR_CRATE } else { mapped };
                        *dst = final_a;
                        if mk == Some(final_a)
                            && kd == kind::IDENT
                            && off > 0
                            && off + 1 < n_lg
                            && lg.kind[off - 1] == kind::OPEN_BRACE
                            && lg.kind[off + 1] == kind::CLOSE_BRACE
                            && k < bodies.len()
                        {
                            dv.as_mut().unwrap().push(((first + t0 + off) as u32 - 1, bodies[k]));
                            k += 1;
                        }
                    }
                    if let Some(dv) = dv {
                        debug_assert_eq!(k, bodies.len());
                        defers_ptr.write(j, dv);
                    }
                    concorde_lex::mark_edition(&lg.kind, dflags, daux, ed);
                }
            }
        });
        // SAFETY: every token in `first..first + n_tok` was written above.
        unsafe { self.toks.set_len(first + n_tok) };
        outs.reserve(n_items);
        for (j, ((item, _), defers)) in who.into_iter().zip(defers_per).enumerate() {
            let (lo, hi) = (first + tok_off[j], first + tok_off[j + 1]);
            let mut o = Out::new(lo as u32, hi as u32, item, NONE, 0, ctxs[j], (0, 0));
            o.derive_defers = defers;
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

    /// `crate_marker` in derive text is `$crate`.
    pub(crate) fn fix_derive_tokens_with(&mut self, lo: usize, hi: usize, crate_marker: &str) {
        let Some(crate_sym) = self.syms.find(&self.src, crate_marker.as_bytes()) else { return };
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
        let (text, crate_marker) = self.derive_body_text(item, list_idx)?;
        let r = self.add_synth_batch(&[text.as_str()], &[ctx])?[0];
        self.fix_derive_tokens_with(r.0, r.1, &crate_marker);
        self.mark_derive_edition(item, r.0, r.1);
        Ok(r)
    }

    /// The text and crate-marker sentinel of the `{ body }` of the derive `list_idx` of `item`.
    pub(crate) fn derive_body_text(&self, item: u32, list_idx: u32) -> Result<(String, Cow<'static, str>), String> {
        self.derive_body_texts(item, &[list_idx]).pop().expect("one text")
    }

    /// The texts and crate-marker sentinels of the `{ body }` of the derives `list_idxs` of `item`, which is looked
    /// at once for all of them (read-only, so many items can be done at once).
    pub(crate) fn derive_body_texts(
        &self,
        item: u32,
        list_idxs: &[u32],
    ) -> Vec<Result<(String, Cow<'static, str>), String>> {
        let list = derive_list(self, item as usize);
        let need_defaults =
            list_idxs.iter().any(|&idx| list.get(idx as usize).is_some_and(|(n, _)| n == "Default"));
        let info = item_info_with(
            self,
            item as usize,
            ItemInfoNeed {
                header_clauses: false,
                variants: true,
                field_tys: false,
                field_defaults: need_defaults,
                check_enum_default: need_defaults,
            },
        );
        let crate_marker = info.fresh_marker(DEFAULT_CRATE_MARKER);
        let body_marker = Cow::Borrowed(DEFAULT_BODY_MARKER);
        let has_copy = list.iter().any(|(n, _)| n == "Copy");
        let text = |list_idx: u32| -> Result<(String, Cow<'static, str>), String> {
            let (name, is_const) = list.get(list_idx as usize).cloned().ok_or("derive list changed")?;
            let mut bd = Bd::new(BodyMode::Only, crate_marker.clone(), body_marker.clone());
            impls::derive(&info, &name, is_const, has_copy, &mut bd).ok_or("derive disappeared")?;
            Ok((bd.captured.ok_or("derive has no body")?, crate_marker.clone()))
        };
        list_idxs.iter().map(|&i| text(i)).collect()
    }
}
