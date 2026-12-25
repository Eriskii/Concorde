//! `Facts` from the dump, the solver world and the resolver tables.

use crate::ast::{NONE, k};
use crate::facts::Facts;
use concorde_cpu::FxSet;
use concorde_resolve::Resolved;
use concorde_resolve::consts::{ABSENT, NS_TYPE, PUBLIC, dk, imp, res, slot};
use concorde_resolve::harness::Corpus;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::World as SWorld;
use concorde_ty::solve_cpu::tcx::FxMap;

/// Runs `f` over `slice` in up to `max_pieces` scoped threads (first chunk on the calling thread) when
/// `slice.len() >= min_len && max_pieces > 1`.
pub(super) fn par_chunks<T: Sync, R: Send>(
    slice: &[T],
    max_pieces: usize,
    min_len: usize,
    f: impl Fn(&[T]) -> R + Sync,
) -> Vec<R> {
    let pieces = max_pieces.max(1);
    if slice.len() < min_len || pieces == 1 {
        return vec![f(slice)];
    }
    let per = slice.len().div_ceil(pieces);
    let f_ref = &f;
    std::thread::scope(|sc| {
        let mut it = slice.chunks(per);
        let first = it.next().unwrap();
        let hs: Vec<_> = it.map(|ch| sc.spawn(move || f_ref(ch))).collect();
        let mut out = Vec::with_capacity(pieces);
        out.push(f_ref(first));
        out.extend(hs.into_iter().map(|h| h.join().expect("par_chunks worker")));
        out
    })
}

/// Iterates direct children of AST node `node` in a flat preorder arena (`size` array).
fn ast_kids(size: &[u32], node: u32) -> impl Iterator<Item = u32> + '_ {
    let mut ch = node + 1;
    let end = node + size[node as usize];
    std::iter::from_fn(move || {
        (ch < end).then(|| {
            let cur = ch;
            ch += size[cur as usize].max(1);
            cur
        })
    })
}

/// `(own, total)` generics counts of def `p` from the collected tables (what `SWorld::build` records).
fn generics(d: &Dump<'_>, p: u32) -> (u32, u32) {
    let node = d.defs[p as usize].node;
    match d.l.ginfo.as_slice().get(node as usize) {
        Some(g) if node != NONE => (g[0], g[2]),
        _ => (0, 0),
    }
}

/// Headroom for synthetic / opaque defs appended during `prepare_world`'s serial tail (`tait`, `synth`, `anon_consts`)
/// so the first `new_opaque_def_named` push does not double-reallocate every ~350k-entry per-def Vec.
const SYNTH_SLACK: usize = 4096;

/// Everything the dump alone gives: not the def paths (`DefPaths::build`), the symbol texts (`sym_texts`), the
/// traits in scope (`scope_traits_all`), the stability facts (`stability`) and the tables of `facts_world`, which the
/// caller computes on other threads and after the solver world. Also returns the def ids of tuple structs and tuple
/// variants (`f.ctor[id] == 1`) for `tail::ctor_sigs`, and `(owner_def, trait_def)` pairs for traits declared directly
/// inside fn/const/static bodies so `body_traits` does not rescan `dump.defs`.
pub fn facts(d: &Dump<'_>) -> (Facts, Vec<u32>, Vec<(u32, u32)>) {
    let n = d.defs.len();
    let cap = n + SYNTH_SLACK;
    let mut parents = Vec::with_capacity(cap);
    let mut names = Vec::with_capacity(cap);
    let mut module_of = Vec::with_capacity(cap);
    let mut krate = Vec::with_capacity(cap);
    let n_conts = d.r.n(slot::CONTS);
    let mut cont_def = vec![NONE; n_conts];
    let mut ids_dense = true;
    for (idx, x) in d.defs.iter().enumerate() {
        ids_dense &= x.id as usize == idx;
        parents.push(x.parent);
        names.push(x.name);
        module_of.push(x.module);
        krate.push(x.krate);
        if x.cidx != NONE {
            let cu = x.cidx as usize;
            if cu >= cont_def.len() {
                cont_def.resize(cu + 1, NONE);
            }
            cont_def[cu] = x.id;
        }
    }
    let mut ctor = Vec::with_capacity(cap);
    ctor.resize(n, 0);
    let mut f = Facts {
        parents,
        names,
        module_of,
        krate,
        ctor,
        fields: FxMap::with_capacity_and_hasher(n / 12, Default::default()),
        variants: FxMap::with_capacity_and_hasher(n / 24, Default::default()),
        lifetimes: FxMap::with_capacity_and_hasher(n / 32, Default::default()),
        param_index: FxMap::with_capacity_and_hasher(n / 8, Default::default()),
        param_defs: FxMap::with_capacity_and_hasher(n / 12, Default::default()),
        field_vis: FxMap::with_capacity_and_hasher(n / 8, Default::default()),
        ..Default::default()
    };
    let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
    let defs_slice = d.defs.as_slice();
    let mut tuple_ctors: Vec<u32> = Vec::with_capacity(n / 32);
    let mut local_traits: Vec<(u32, u32)> = Vec::new();
    // Coalesce contiguous AST-ordered runs of fields/variants sharing the same parent into one map probe.
    let flush_run = |map: &mut FxMap<u32, Vec<u32>>, rp: &mut u32, rids: &mut Vec<u32>| {
        if *rp != NONE {
            match map.entry(*rp) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(std::mem::take(rids));
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    o.get_mut().extend_from_slice(rids);
                    rids.clear();
                }
            }
            *rp = NONE;
        }
    };
    let (mut fld_parent, mut fld_ids) = (NONE, Vec::new());
    let (mut var_parent, mut var_ids) = (NONE, Vec::new());
    let (mut par_parent, mut par_ids) = (NONE, Vec::new());
    let (mut par_base, mut par_seen) = (0u32, 0u32);
    let record_lifetimes = |f: &mut Facts, id: u32, node: u32| {
        // In `concorde-syntax` (`STRUCT`/`ENUM`/`UNION`/`TRAIT`), `GENERICS` immediately follows leading
        // `ATTR`/`VIS_PATH`/`IMPL_RESTRICT`/`ABI` children: stop on the first body/where/field/variant child instead
        // of walking every field or variant of non-generic items.
        let mut gn = NONE;
        for ch in ast_kids(size, node) {
            let ck = concorde_syntax::ast::kind_of(head[ch as usize]);
            if ck == concorde_syntax::ast::GENERICS {
                gn = ch;
                break;
            }
            if !matches!(
                ck,
                concorde_syntax::ast::ATTR
                    | concorde_syntax::ast::VIS_PATH
                    | concorde_syntax::ast::IMPL_RESTRICT
                    | concorde_syntax::ast::ABI
            ) {
                break;
            }
        }
        if gn != NONE {
            let n = ast_kids(size, gn)
                .filter(|&g| concorde_syntax::ast::kind_of(head[g as usize]) == concorde_syntax::ast::LIFETIME_PARAM)
                .count() as u8;
            if n > 0 {
                f.lifetimes.insert(id, n);
            }
        }
    };
    let mut run_body = |f: &mut Facts, mut inline_has_self: Option<&mut [bool]>| {
        let is_ty_kind = |kd| (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd);
        for def in &d.defs {
            let id = def.id;
            match def.kind {
                dk::FN => {
                    if let Some(hs) = inline_has_self.as_deref_mut()
                        && def.node != NONE
                    {
                        hs[id as usize] = has_self_param(head, size, def.node);
                    }
                }
                dk::ASSOC_FN => {
                    if def.vis != PUBLIC
                        && d.defs.get(def.parent as usize).is_some_and(|p| p.kind == dk::IMPL)
                        && let Some(&m) = cont_def.get(def.vis as usize).filter(|&&m| m != NONE)
                    {
                        f.field_vis.insert(id, m);
                    }
                    if let Some(hs) = inline_has_self.as_deref_mut()
                        && def.node != NONE
                    {
                        hs[id as usize] = has_self_param(head, size, def.node);
                    }
                }
                dk::ASSOC_CONST => {
                    if def.vis != PUBLIC
                        && d.defs.get(def.parent as usize).is_some_and(|p| p.kind == dk::IMPL)
                        && let Some(&m) = cont_def.get(def.vis as usize).filter(|&&m| m != NONE)
                    {
                        f.field_vis.insert(id, m);
                    }
                }
                dk::FIELD => {
                    if def.vis != PUBLIC
                        && let Some(&m) = cont_def.get(def.vis as usize).filter(|&&m| m != NONE)
                    {
                        f.field_vis.insert(id, m);
                    }
                    if def.parent != NONE {
                        if def.parent != fld_parent {
                            flush_run(&mut f.fields, &mut fld_parent, &mut fld_ids);
                            fld_parent = def.parent;
                        }
                        fld_ids.push(id);
                    }
                }
                dk::STRUCT => {
                    if def.node != NONE {
                        let fl = concorde_syntax::ast::flags_of(head[def.node as usize]);
                        f.ctor[id as usize] = if fl & concorde_syntax::ast::F_TUPLE != 0 {
                            tuple_ctors.push(id);
                            1
                        } else if fl & concorde_syntax::ast::F_NAMED != 0 {
                            2
                        } else {
                            0
                        };
                        record_lifetimes(f, id, def.node);
                    }
                }
                dk::VARIANT => {
                    if def.node != NONE {
                        let fl = concorde_syntax::ast::flags_of(head[def.node as usize]);
                        f.ctor[id as usize] = if fl & concorde_syntax::ast::F_TUPLE != 0 {
                            tuple_ctors.push(id);
                            1
                        } else if fl & concorde_syntax::ast::F_NAMED != 0 {
                            2
                        } else {
                            0
                        };
                    }
                    if def.parent != NONE {
                        if def.parent != var_parent {
                            flush_run(&mut f.variants, &mut var_parent, &mut var_ids);
                            var_parent = def.parent;
                        }
                        var_ids.push(id);
                    }
                }
                dk::ENUM | dk::UNION => {
                    if def.node != NONE {
                        record_lifetimes(f, id, def.node);
                    }
                }
                dk::TRAIT => {
                    if def.parent != NONE {
                        let p = d.defs[def.parent as usize];
                        if matches!(p.kind, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
                            local_traits.push((p.id, id));
                        }
                    }
                    if def.node != NONE {
                        record_lifetimes(f, id, def.node);
                    }
                }
                dk::TY_PARAM | dk::CONST_PARAM if def.parent != NONE => {
                    let p = def.parent;
                    if p != par_parent {
                        flush_run(&mut f.param_defs, &mut par_parent, &mut par_ids);
                        par_parent = p;
                        let (own, total) = generics(d, p);
                        let own_off = total.saturating_sub(own);
                        let self_off = (d.defs[p as usize].kind == dk::TRAIT) as u32;
                        par_base = own_off + self_off;
                        par_seen = f.param_defs.get(&p).map_or(0, |v| v.len() as u32);
                    }
                    let pos = par_seen;
                    par_seen += 1;
                    par_ids.push(id);
                    let pidx = par_base + pos;
                    f.param_index.insert(id, pidx);
                    if def.kind == dk::CONST_PARAM {
                        f.const_params.entry(p).or_default().push(pidx);
                        if def.node != NONE
                            && let Some(ch) = ast_kids(size, def.node)
                                .find(|&ch| is_ty_kind(concorde_syntax::ast::kind_of(head[ch as usize])))
                            && let Some(t) = d.out_of(ch)
                        {
                            f.const_param_ty.insert(id, t);
                        }
                    }
                    if def.node != NONE
                        && concorde_syntax::ast::flags_of(head[def.node as usize])
                            & concorde_syntax::ast::F_HAS_DEFAULT
                            != 0
                    {
                        let last = ast_kids(size, def.node)
                            .filter(|&ch| {
                                let kd = concorde_syntax::ast::kind_of(head[ch as usize]);
                                if def.kind == dk::CONST_PARAM {
                                    kd == concorde_syntax::ast::CONST_ARG
                                } else {
                                    is_ty_kind(kd)
                                }
                            })
                            .last();
                        if let Some(last) = last
                            && let Some(t) = d.out_of(last)
                        {
                            f.param_default.insert(id, t);
                        }
                    }
                }
                _ => {}
            }
        }
        flush_run(&mut f.fields, &mut fld_parent, &mut fld_ids);
        flush_run(&mut f.variants, &mut var_parent, &mut var_ids);
        flush_run(&mut f.param_defs, &mut par_parent, &mut par_ids);
    };
    let has_self = if concorde_cpu::Capabilities::global().cpu_threads >= 3 && n >= 4096 {
        std::thread::scope(|sc| {
            let hs = sc.spawn(move || has_self_all(defs_slice, head, size, ids_dense));
            run_body(&mut f, None);
            hs.join().expect("has_self_all thread")
        })
    } else {
        let mut hs = Vec::with_capacity(cap);
        hs.resize(n, false);
        run_body(&mut f, Some(&mut hs));
        hs
    };
    f.has_self = has_self;
    (f, tuple_ctors, local_traits)
}

type Parsed = concorde_resolve::harness::Parsed;

/// The tokens' columns and source bytes (`Parsed::tok_text` without an allocation or a Metal call per token: the
/// passes below classify `#`/`!`/`[`/`]`/doc-comments via `kind`/`aux` alone and only slice `src` on matched attrs).
#[derive(Clone, Copy)]
struct Toks<'a> {
    kind: &'a [u8],
    aux: &'a [u32],
    lo: &'a [u32],
    hi: &'a [u32],
    src: &'a [u8],
}

impl<'a> Toks<'a> {
    fn new(p: &'a Parsed) -> Toks<'a> {
        Toks {
            kind: p.lex.kind.as_slice(),
            aux: p.lex.aux.as_slice(),
            lo: p.lex.lo.as_slice(),
            hi: p.lex.hi.as_slice(),
            src: p.src(),
        }
    }

    /// The source bytes of token `t`.
    #[inline]
    fn get(self, t: usize) -> &'a [u8] {
        &self.src[self.lo[t] as usize..self.hi[t] as usize]
    }

    #[inline]
    fn is_doc(self, t: usize) -> bool {
        self.kind[t] == concorde_lex::TokenKind::DocComment as u8
    }

    #[inline]
    fn is_punct(self, t: usize, ch: u8) -> bool {
        self.kind[t] == concorde_lex::TokenKind::Punct as u8 && self.aux[t] == ch as u32
    }

    /// `+1` for `(`/ `[`/ `{`, `-1` for `)`/ `]`/ `}`, `0` otherwise (`TokenKind::OpenParen..=CloseBrace` = `13..=18`).
    #[inline]
    fn delim_delta(self, t: usize) -> i32 {
        const OPEN_PAREN: u8 = concorde_lex::TokenKind::OpenParen as u8;
        let d = self.kind[t].wrapping_sub(OPEN_PAREN);
        if d < 6 { 1 - 2 * ((d & 1) as i32) } else { 0 }
    }
}

/// The token texts of the attribute group `#[ .. ]` / `#![ .. ]` that starts at token `t` (at `#`; an inner one starts
/// with `!`) into `out` (cleared first), and the token after it; `None` when `t` does not start one. At most 256
/// tokens.
fn attr_toks<'a>(p: Toks<'a>, t: usize, end: usize, out: &mut Vec<&'a [u8]>) -> Option<usize> {
    out.clear();
    if t >= end || !p.is_punct(t, b'#') {
        return None;
    }
    let mut i = t + 1;
    if i < end && p.is_punct(i, b'!') {
        out.push(b"!");
        i += 1;
    }
    if i >= end || p.kind[i] != concorde_lex::TokenKind::OpenBracket as u8 {
        return None;
    }
    let mut depth = 0i32;
    while i < end && out.len() < 257 {
        depth += p.delim_delta(i);
        out.push(p.get(i));
        i += 1;
        if depth == 0 {
            return Some(i);
        }
    }
    None
}

/// `attr_toks` as owned strings.
fn attr_at(p: Toks<'_>, t: usize, end: usize) -> Option<(Vec<String>, usize)> {
    let mut toks = vec![];
    let next = attr_toks(p, t, end, &mut toks)?;
    Some((toks.iter().map(|s| String::from_utf8_lossy(s).into_owned()).collect(), next))
}

/// The first token of the attribute group that ends with the `]` at token `end - 1`, if it is one (`#` then `[`, or
/// `#` `!` `[`): the token the backward walks over an item's attributes go on from. At most 256 tokens back.
fn attr_before(p: Toks<'_>, end: usize) -> Option<usize> {
    let (mut j, mut depth, mut open) = (end - 1, 0i32, None);
    for _ in 0..256 {
        depth -= p.delim_delta(j);
        if depth == 0 {
            open = Some(j);
            break;
        }
        if j == 0 {
            break;
        }
        j -= 1;
    }
    open.filter(|&o| o > 0 && p.is_punct(o - 1, b'#')).map(|o| o - 1)
}

/// The token texts of the outer attribute groups of the item at `node` (`attr_at`'s), found forward from its first
/// token and backward from it (an item may start after its attributes), at most 32 each way.
pub(super) fn outer_attrs(parsed: &Parsed, node: u32) -> Vec<Vec<String>> {
    let (p, n_tok) = (Toks::new(parsed), parsed.n_tokens());
    let mut out = vec![];
    if node as usize >= parsed.ast.tok_lo.as_slice().len() {
        return out;
    }
    let t0 = (parsed.ast.tok_lo.as_slice()[node as usize] as usize).min(n_tok);
    let mut t = t0;
    for _ in 0..32 {
        if t < n_tok && p.is_doc(t) {
            t += 1;
            continue;
        }
        let Some((toks, next)) = attr_at(p, t, n_tok) else { break };
        out.push(toks);
        t = next;
    }
    let mut end = t0;
    for _ in 0..32 {
        if end == 0 {
            break;
        }
        if p.is_doc(end - 1) {
            end -= 1;
            continue;
        }
        if p.kind[end - 1] != concorde_lex::TokenKind::CloseBracket as u8 {
            break;
        }
        let Some(hash) = attr_before(p, end) else { break };
        if let Some((toks, _)) = attr_at(p, hash, n_tok) {
            out.push(toks);
        }
        end = hash;
    }
    out
}

/// Advances past an attribute group `#[ .. ]` / `#![ .. ]` starting at `t`, populating `out` only when it is an
/// outer `#[unstable(..)]` group (reads only `kind`/`aux` on non-`unstable` attributes — zero `src` cache misses).
/// Returns `(next_tok, is_unstable)`.
fn skip_or_unstable_attr<'a>(
    p: Toks<'a>,
    t: usize,
    end: usize,
    unstable_sym: Option<u32>,
    out: &mut Vec<&'a [u8]>,
) -> Option<(usize, bool)> {
    if t >= end || !p.is_punct(t, b'#') {
        return None;
    }
    let mut i = t + 1;
    let mut inner = false;
    if i < end && p.is_punct(i, b'!') {
        inner = true;
        i += 1;
    }
    if i >= end || p.kind[i] != concorde_lex::TokenKind::OpenBracket as u8 {
        return None;
    }
    if !inner && i + 1 < end && p.kind[i + 1] == concorde_lex::TokenKind::Ident as u8 {
        let is_unst = match unstable_sym {
            Some(sym) => p.aux[i + 1] == sym,
            None => p.get(i + 1) == b"unstable",
        };
        if is_unst {
            return attr_toks(p, t, end, out).map(|next| (next, true));
        }
    }
    let mut depth = 0i32;
    let limit = (i + 257 - inner as usize).min(end);
    while i < limit {
        depth += p.delim_delta(i);
        i += 1;
        if depth == 0 {
            return Some((i, false));
        }
    }
    None
}

/// The feature of an outer `#[unstable(feature = "..", ..)]` group (`toks` from `attr_toks`).
fn unstable_feature(toks: &[&[u8]]) -> Option<String> {
    if toks.first().is_none_or(|x| *x != b"[") || toks.get(1).is_none_or(|x| *x != b"unstable") {
        return None;
    }
    let k = toks.iter().position(|x| *x == b"feature")?;
    let lit = toks.get(k + 2).filter(|_| toks.get(k + 1).is_some_and(|x| *x == b"="))?;
    Some(String::from_utf8_lossy(lit).trim_matches('"').to_string())
}

/// rustc picks a stable method over an unstable one whose feature the calling crate does not enable (`u32::widen`,
/// `integer_widen_truncate`, against libm's `HInt::widen`). The inherent methods marked `#[unstable(feature = ..)]`
/// (read from the tokens around the item: the attribute is inert, so it is not in the arena) and each crate's
/// `#![feature(..)]` lists (also inside `cfg_attr`), from the tokens at the start of its root file.
/// Takes optional pre-resolved `(rustc_legacy_const_generics, unstable)` symbol ids from `Expander::syms` (O(1) hash
/// lookup instead of scanning all ~400K symbols).
pub(super) fn stability_with(
    d: &Dump<'_>,
    legacy_opt: Option<Option<u32>>,
    unstable_opt: Option<Option<u32>>,
) -> Stability {
    let mut f = Stability::default();
    let parsed = &d.c.parsed;
    let (p, n_tok, tok_lo) = (Toks::new(parsed), parsed.n_tokens(), parsed.ast.tok_lo.as_slice());
    let n_nodes = tok_lo.len();
    let legacy_sym = match legacy_opt {
        Some(opt) => opt.unwrap_or(NONE),
        None => {
            let sym = d.c.sym_bytes_fn();
            (0..d.c.sym_text_count()).find(|&s| *sym(s) == *b"rustc_legacy_const_generics").unwrap_or(NONE)
        }
    };
    // `Some(None)` means `ex.syms` is prepared and `"unstable"` does not exist anywhere in the workspace, so zero
    // `#[unstable(..)]` attributes can exist; `Some(Some(id))` lets `skip_or_unstable_attr` check `aux == id` in O(1).
    let (has_unstable_sym, unstable_sym) = match unstable_opt {
        Some(None) => (false, None),
        Some(Some(id)) => (true, Some(id)),
        None => (true, None),
    };
    let (head, size, payload) = (parsed.ast.head.as_slice(), parsed.ast.size.as_slice(), parsed.ast.payload.as_slice());
    let tok_hi = parsed.ast.tok_hi.as_slice();
    let all_defs = d.defs.as_slice();
    // `Facts::unstable` is only queried on trait methods and inherent impl methods (never trait-impl methods).
    // A compact bitset over `all_defs.len()` (~4–6 KiB, L1-resident) skips ~75-80% of `ASSOC_FN` forward/backward
    // token walks across std without building a ~1 MiB hash set.
    let n_impls = d.l.index.n_impls.as_slice()[0] as usize;
    let r0 = &d.l.index.irec0.as_slice()[..n_impls];
    let mut inh_impls = vec![0u64; all_defs.len().div_ceil(64)];
    if has_unstable_sym {
        for rec in r0 {
            if rec[0] != NONE && rec[1] == NONE {
                let idx = rec[0] as usize;
                if idx < all_defs.len() {
                    inh_impls[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
        }
    }
    type ScanPart = (Vec<(u32, String)>, Vec<(u32, Vec<u32>)>, Vec<(u32, u32)>, usize);
    let scan_slice = |defs: &[concorde_resolve::output::Def]| -> ScanPart {
        let mut unst = Vec::new();
        let mut leg = Vec::new();
        let mut roots = Vec::new();
        let mut max_crates = 0usize;
        let mut toks = Vec::with_capacity(64);
        let (mut last_parent, mut last_keep) = (NONE, false);
        for def in defs {
            let k1 = def.krate as usize + 1;
            if k1 > max_crates {
                max_crates = k1;
            }
            if def.node == NONE || def.node as usize >= n_nodes {
                continue;
            }
            if def.parent == NONE && def.kind == dk::MOD {
                roots.push((def.krate, def.node));
            }
            let check_unstable = has_unstable_sym
                && match def.kind {
                    dk::TRAIT => def.parent != NONE,
                    dk::ASSOC_FN if def.parent != NONE => {
                        if def.parent != last_parent {
                            last_parent = def.parent;
                            let lp = last_parent as usize;
                            let pk = all_defs[lp].kind;
                            last_keep = pk == dk::TRAIT
                                || (pk == dk::IMPL && ((inh_impls[lp >> 6] >> (lp & 63)) & 1) != 0);
                        }
                        last_keep
                    }
                    _ => false,
                };
            if check_unstable {
                let t0 = (tok_lo[def.node as usize] as usize).min(n_tok);
                let mut found: Option<String> = None;
                let mut t = t0;
                for _ in 0..512 {
                    if t >= n_tok {
                        break;
                    }
                    if p.is_doc(t) {
                        t += 1;
                        continue;
                    }
                    if !p.is_punct(t, b'#') {
                        break;
                    }
                    let Some((next, is_unstable)) = skip_or_unstable_attr(p, t, n_tok, unstable_sym, &mut toks) else {
                        break;
                    };
                    if is_unstable && let Some(ft) = unstable_feature(&toks) {
                        found = Some(ft);
                    }
                    t = next;
                }
                let mut end = t0;
                for _ in 0..512 {
                    if end == 0 {
                        break;
                    }
                    if p.is_doc(end - 1) {
                        end -= 1;
                        continue;
                    }
                    if p.kind[end - 1] != concorde_lex::TokenKind::CloseBracket as u8 {
                        break;
                    }
                    let Some(hash) = attr_before(p, end) else { break };
                    if hash + 2 < n_tok
                        && p.kind[hash + 1] == concorde_lex::TokenKind::OpenBracket as u8
                        && p.kind[hash + 2] == concorde_lex::TokenKind::Ident as u8
                        && unstable_sym.map_or_else(|| p.get(hash + 2) == b"unstable", |s| p.aux[hash + 2] == s)
                        && attr_toks(p, hash, n_tok, &mut toks).is_some()
                        && let Some(ft) = unstable_feature(&toks)
                    {
                        found = Some(ft);
                    }
                    end = hash;
                }
                if let Some(ft) = found {
                    unst.push((def.id, ft));
                }
            }
            if legacy_sym != NONE && matches!(def.kind, dk::FN | dk::ASSOC_FN) {
                let node = def.node as usize;
                let end = node + size[node].max(1) as usize;
                let mut c = node + 1;
                while c < end && concorde_syntax::ast::kind_of(head[c]) == k::ATTR {
                    if payload[c] == legacy_sym {
                        let pos: Vec<u32> = (tok_lo[c] as usize..(tok_hi[c] as usize).min(n_tok))
                            .filter_map(|t| std::str::from_utf8(p.get(t)).ok()?.parse::<u32>().ok())
                            .collect();
                        if !pos.is_empty() {
                            leg.push((def.id, pos));
                        }
                    }
                    c += size[c].max(1) as usize;
                }
            }
        }
        (unst, leg, roots, max_crates)
    };
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
    let parts = par_chunks(&d.defs, pieces, 4096, scan_slice);
    let total_unst: usize = parts.iter().map(|p| p.0.len()).sum();
    f.unstable = FxMap::with_capacity_and_hasher(total_unst + total_unst / 4, Default::default());
    let mut any_unstable_trait = false;
    let mut n_crates = 0usize;
    let mut roots: Vec<(u32, u32)> = Vec::new();
    for (unst, leg, part_roots, max_c) in parts {
        if max_c > n_crates {
            n_crates = max_c;
        }
        roots.extend(part_roots);
        for (id, ft) in unst {
            if all_defs.get(id as usize).is_some_and(|x| x.kind == dk::TRAIT) {
                any_unstable_trait = true;
            }
            f.unstable.insert(id, ft);
        }
        for (id, pos) in leg {
            f.legacy_const.insert(id, pos);
        }
    }
    let mut toks = vec![];
    // The methods of an unstable trait are unstable under its feature (unless marked themselves).
    if any_unstable_trait {
        propagate_unstable_traits(&d.defs, &mut f.unstable);
    }
    f.crate_features = vec![vec![]; n_crates];
    f.crate_edition = (0..n_crates).map(|k| d.c.specs.get(k).map_or(2024, |s| s.edition as u16)).collect();
    for (krate, node) in roots {
        if node as usize >= n_nodes || krate as usize >= n_crates {
            continue;
        }
        let k = krate as usize;
        let mut t = tok_lo[node as usize] as usize;
        let hi = n_tok;
        for _ in 0..8192 {
            if t < hi && p.is_doc(t) {
                t += 1;
                continue;
            }
            let Some(next) = attr_toks(p, t, hi, &mut toks) else { break };
            if toks.first().is_some_and(|x| *x == b"!") {
                let mut i = 0;
                while i < toks.len() {
                    if toks[i] == b"feature" && toks.get(i + 1).is_some_and(|x| *x == b"(") {
                        let mut j = i + 2;
                        while j < toks.len() && toks[j] != b")" {
                            if toks[j] != b"," {
                                f.crate_features[k].push(String::from_utf8_lossy(toks[j]).into_owned());
                            }
                            j += 1;
                        }
                        i = j;
                    }
                    i += 1;
                }
            }
            t = next;
        }
    }
    f
}

/// Propagates a trait's `#[unstable(feature = ..)]` onto any of its associated methods that lack an explicit feature
/// mark, checking `defs[parent].kind == dk::TRAIT` first and caching contiguous trait parents to skip ~90% of
/// impl-method hash probes.
fn propagate_unstable_traits(defs: &[concorde_resolve::output::Def], unstable: &mut FxMap<u32, String>) {
    let mut to_add: Vec<(u32, String)> = Vec::new();
    let (mut last_parent, mut last_ft): (u32, Option<&str>) = (NONE, None);
    for def in defs {
        if def.kind != dk::ASSOC_FN || def.parent == NONE {
            continue;
        }
        if def.parent != last_parent {
            last_parent = def.parent;
            last_ft = (defs[last_parent as usize].kind == dk::TRAIT)
                .then(|| unstable.get(&last_parent).map(String::as_str))
                .flatten();
        }
        if let Some(ft) = last_ft
            && !unstable.contains_key(&def.id)
        {
            to_add.push((def.id, ft.to_string()));
        }
    }
    unstable.extend(to_add);
}

/// What `stability` finds: `Facts::unstable`, `crate_features`, `crate_edition` and `legacy_const`.
#[derive(Default)]
pub struct Stability {
    pub unstable: FxMap<u32, String>,
    pub legacy_const: FxMap<u32, Vec<u32>>,
    pub crate_features: Vec<Vec<String>>,
    pub crate_edition: Vec<u16>,
}

/// The tables that need the solver world: generics counts and inherent impls; and the method indices, made from the
/// dump beside the solver world (`method_indices`).
pub fn facts_world(f: &mut Facts, w: &SWorld, methods: MethodIndices) {
    let mut gt = Vec::with_capacity(w.gen_total.len() + SYNTH_SLACK);
    gt.extend_from_slice(&w.gen_total);
    f.gen_total = gt;
    f.inherent.reserve(w.impls.len() / 8);
    for (i, im) in w.impls.iter().enumerate() {
        if im.trait_def == NONE && im.simp != u32::MAX {
            f.inherent.entry(im.simp).or_default().push(i as u32);
        }
    }
    (f.methods_by_name, f.inherent_methods) = methods;
}

/// `Facts::methods_by_name` and `Facts::inherent_methods`.
pub type MethodIndices = (FxMap<u32, Vec<(u32, u32)>>, FxMap<(u32, u32), Vec<(u32, u32)>>);

/// The method indices from the dump alone: the rows the solver world's impl records and associated items
/// (`World::build`) come from, the index's impl records and the associated fns of traits and impls by (parent, name),
/// the last def of a key winning. So they are made on a thread of their own beside the solver world.
pub fn method_indices(d: &Dump<'_>) -> MethodIndices {
    use std::collections::hash_map::Entry;
    let ix = &d.l.index;
    let n_impls = ix.n_impls.as_slice()[0] as usize;
    let (r0, r1) = (&ix.irec0.as_slice()[..n_impls], &ix.irec1.as_slice()[..n_impls]);
    let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
    // In shards by parent on threads of their own: a key of the associated items is (parent, name), so each shard's
    // map is the whole map's part for its parents. When `cpu_threads <= 2` (concurrent Cargo `build.rs` workers where
    // `prepare_world` already fills both cores with `world` + `aux`), run 1 shard inline to avoid oversubscription
    // and skip the cross-shard map merge.
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let shards = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) as u32 };
    let inh_cap = n_impls / (2 * shards as usize) + 16;
    // The shards read the dump's def list and arrays only (`super::Ro`).
    let dr = super::Ro(d);
    let shard = move |s: u32| -> MethodIndices {
        // The whole wrapper moves in (a closure would capture only the field it names).
        let dump = dr;
        let d = dump.0;
        let impls = (0..n_impls).map(|k| (r0[k][0], r0[k][1], r1[k][0])).filter(|i| i.0 % shards == s);
        let has_self = |x: u32| has_self_param(head, size, d.defs[x as usize].node);
        method_indices_shard(&d.defs, impls, inh_cap, s, shards, has_self)
    };
    let parts = super::bodies::par_index_on(true, shards as usize, shards as usize, |s| shard(s as u32));
    // The shards' lists of one key together, sorted once at the end.
    fn merge_sorted<K: Eq + std::hash::Hash, V: Ord>(dst: &mut FxMap<K, Vec<V>>, src: FxMap<K, Vec<V>>) {
        for (k, v) in src {
            match dst.entry(k) {
                Entry::Vacant(e) => {
                    e.insert(v);
                }
                Entry::Occupied(mut e) => e.get_mut().extend(v),
            }
        }
    }
    let (mut by_name, mut inherent) = if parts.len() == 1 {
        parts.into_iter().next().unwrap()
    } else {
        let by_extra: usize = parts[1..].iter().map(|p| p.0.len()).sum();
        let inh_extra: usize = parts[1..].iter().map(|p| p.1.len()).sum();
        let mut it = parts.into_iter();
        let (mut by_name, mut inherent) = it.next().unwrap();
        by_name.reserve(by_extra);
        inherent.reserve(inh_extra);
        for (b, i) in it {
            merge_sorted(&mut by_name, b);
            merge_sorted(&mut inherent, i);
        }
        (by_name, inherent)
    };
    for v in by_name.values_mut().chain(inherent.values_mut()) {
        if v.len() > 1 {
            v.sort_unstable();
        }
    }
    (by_name, inherent)
}

/// One shard (`parent % shards == s`) of `method_indices`: builds `inh_simp` first so trait-impl `ASSOC_FN`s
/// (~75-80% of all `dk::IMPL` methods) are skipped before `assoc` insertion and `has_self_param` AST walks, while
/// preserving exact last-def-wins deduplication for every trait and inherent impl.
fn method_indices_shard(
    defs: &[concorde_resolve::output::Def],
    impls: impl Iterator<Item = (u32, u32, u32)>,
    inh_cap: usize,
    shard: u32,
    shards: u32,
    has_self: impl Fn(u32) -> bool,
) -> MethodIndices {
    let mut inh_simp: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(inh_cap, Default::default());
    for (def, trait_def, simp) in impls {
        if trait_def == NONE && simp != u32::MAX && def != NONE {
            inh_simp.insert(def, simp);
        }
    }
    let assoc_cap = (defs.len() / (16 * shards as usize)).max(64);
    // Maps `(parent, name) -> (item_id, simp_or_max)` (`u32::MAX` for trait methods) so loop 2 dispatches directly
    // without probing `inh_simp` or `defs[parent]` again and `inh_simp` is freed before allocating output maps.
    let mut assoc: FxMap<(u32, u32), (u32, u32)> = FxMap::with_capacity_and_hasher(assoc_cap, Default::default());
    let (mut last_parent, mut last_keep, mut last_simp) = (NONE, false, u32::MAX);
    for def in defs {
        if def.kind != dk::ASSOC_FN || def.parent == NONE || def.parent % shards != shard {
            continue;
        }
        if def.parent != last_parent {
            last_parent = def.parent;
            let pk = defs[last_parent as usize].kind;
            if pk == dk::TRAIT {
                last_keep = true;
                last_simp = u32::MAX;
            } else if pk == dk::IMPL
                && let Some(&simp) = inh_simp.get(&last_parent)
            {
                last_keep = true;
                last_simp = simp;
            } else {
                last_keep = false;
            }
        }
        if last_keep {
            assoc.insert((def.parent, def.name & 0x7FFF_FFFF), (def.id, last_simp));
        }
    }
    drop(inh_simp);
    let mut by_name: FxMap<u32, Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(inh_cap / 2, Default::default());
    let mut inherent: FxMap<(u32, u32), Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(inh_cap, Default::default());
    for ((parent, name), (item, simp)) in assoc {
        if !has_self(item) {
            continue;
        }
        if simp == u32::MAX {
            by_name.entry(name).or_default().push((parent, item));
        } else {
            inherent.entry((simp, name)).or_default().push((parent, item));
        }
    }
    (by_name, inherent)
}

/// `Facts::has_self` of every def, in pieces on threads (a walk to the params of each of the 80k fns, random reads of
/// the arena; a def's slot is its id, which is its index when `ids_dense`, else on this thread).
fn has_self_all(defs: &[concorde_resolve::output::Def], head: &[u32], size: &[u32], ids_dense: bool) -> Vec<bool> {
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
    let n = defs.len();
    let mut out = Vec::with_capacity(n + SYNTH_SLACK);
    out.resize(n, false);
    let one = |def: &concorde_resolve::output::Def| {
        matches!(def.kind, dk::ASSOC_FN | dk::FN) && def.node != NONE && has_self_param(head, size, def.node)
    };
    if pieces == 1 || !ids_dense {
        for def in defs {
            out[def.id as usize] = one(def);
        }
        return out;
    }
    let per = n.div_ceil(pieces).max(1);
    let one = &one;
    std::thread::scope(|sc| {
        let mut jobs = out.chunks_mut(per).zip(defs.chunks(per)).map(|(chunk, defs)| {
            move || {
                for (slot, def) in chunk.iter_mut().zip(defs) {
                    *slot = one(def);
                }
            }
        });
        let first = jobs.next();
        for job in jobs {
            sc.spawn(job);
        }
        if let Some(mut job) = first {
            job();
        }
    });
    out
}

/// Whether the fn whose item node is `node` takes `self` (`Facts::has_self`): its params' first child.
fn has_self_param(head: &[u32], size: &[u32], node: u32) -> bool {
    if node == NONE {
        return false;
    }
    for ch in ast_kids(size, node) {
        if concorde_syntax::ast::kind_of(head[ch as usize]) == k::PARAMS {
            return size[ch as usize] > 1 && concorde_syntax::ast::kind_of(head[(ch + 1) as usize]) == k::SELF_PARAM;
        }
    }
    false
}

/// The text of every symbol (`Facts::syms`), built directly from raw slices (avoiding per-symbol Metal buffer calls)
/// and parallelized across threads on large workspaces.
pub fn sym_texts(c: &Corpus) -> Vec<String> {
    let total = c.sym_text_count() as usize;
    let sym_lo = c.parsed.lex.sym_lo.as_slice();
    let sym_hi = c.parsed.lex.sym_hi.as_slice();
    let src = c.parsed.src();
    let n_lex = c.n_lex_symbols;
    let crate_syms = c.crate_sym_names.as_slice();
    let make_one = |i: usize| -> String {
        if i < n_lex {
            let lo = sym_lo[i];
            if lo == u32::MAX {
                concorde_lex::sym::PRESEEDED.get(i).copied().unwrap_or("").to_owned()
            } else {
                let bytes = &src[lo as usize..sym_hi[i] as usize];
                if bytes.is_ascii() {
                    // SAFETY: every ASCII byte (`< 0x80`) is strictly valid UTF-8.
                    unsafe { String::from_utf8_unchecked(bytes.to_vec()) }
                } else {
                    String::from_utf8_lossy(bytes).into_owned()
                }
            }
        } else if let Some(s) = crate_syms.get(i - n_lex) {
            s.clone()
        } else {
            format!("_gensym{i}")
        }
    };
    let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
    let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
    if total < 8192 || pieces == 1 {
        return (0..total).map(make_one).collect();
    }
    let per = total.div_ceil(pieces);
    let make_ref = &make_one;
    struct StrSlotPtr(*mut std::mem::MaybeUninit<String>);
    impl StrSlotPtr {
        #[inline]
        fn get(&self) -> *mut std::mem::MaybeUninit<String> {
            self.0
        }
    }
    // SAFETY: each chunk `lo..hi` is disjoint and uniquely owned by one scoped worker.
    unsafe impl Sync for StrSlotPtr {}
    let mut out: Vec<std::mem::MaybeUninit<String>> = Vec::with_capacity(total);
    // SAFETY: `MaybeUninit<String>` requires no initialization; every slot `0..total` is written once below.
    unsafe { out.set_len(total) };
    let out_ptr = StrSlotPtr(out.as_mut_ptr());
    let fill = |lo: usize, hi: usize| {
        for i in lo..hi {
            // SAFETY: `i` in `lo..hi <= total` and uniquely owned by this worker.
            unsafe { (*out_ptr.get().add(i)).write(make_ref(i)) };
        }
    };
    let fill_ref = &fill;
    std::thread::scope(|sc| {
        let mut hs = Vec::with_capacity(pieces - 1);
        for p in 0..pieces - 1 {
            let lo = (p * per).min(total);
            let hi = ((p + 1) * per).min(total);
            hs.push(sc.spawn(move || fill_ref(lo, hi)));
        }
        let lo = ((pieces - 1) * per).min(total);
        fill_ref(lo, total);
        for h in hs {
            h.join().expect("sym_texts chunk");
        }
    });
    let mut out = std::mem::ManuallyDrop::new(out);
    // SAFETY: every element in `0..total` was initialized once across the disjoint chunks covering `0..total`.
    unsafe { Vec::from_raw_parts(out.as_mut_ptr().cast::<String>(), total, out.capacity()) }
}

/// The containers of the crate preludes the traits in scope include: `core::prelude::rust_2024` (for `core` and
/// `alloc`) and `std::prelude::rust_2024`. Uses pre-resolved `(rust_2024, prelude, core, std)` symbol ids from
/// `Expander::syms` when available (zero per-module source-byte slice lookups).
pub(super) fn preludes_with(d: &Dump<'_>, syms: Option<[Option<u32>; 4]>) -> [Option<u32>; 2] {
    if let Some([s_2024, s_pre, s_core, s_std]) = syms {
        let (Some(s_2024), Some(s_pre)) = (s_2024, s_pre) else {
            return [None, None];
        };
        let (mut core_p, mut std_p) = (None, None);
        for x in &d.defs {
            if x.cidx != NONE
                && x.kind == dk::MOD
                && x.name == s_2024
                && x.parent != NONE
                && d.defs[x.parent as usize].kind == dk::MOD
                && d.defs[x.parent as usize].name == s_pre
            {
                let r = d.defs[x.parent as usize].parent;
                if r != NONE && d.defs[r as usize].parent == NONE && d.defs[r as usize].kind == dk::MOD {
                    let rn = d.defs[r as usize].name;
                    if core_p.is_none() && s_core == Some(rn) {
                        core_p = Some(x.cidx);
                    } else if std_p.is_none() && s_std == Some(rn) {
                        std_p = Some(x.cidx);
                    }
                    if core_p.is_some() && std_p.is_some() {
                        break;
                    }
                }
            }
        }
        return [core_p, std_p];
    }
    let sym = d.c.sym_bytes_fn();
    let named = |x: u32, name: &[u8]| d.defs[x as usize].kind == dk::MOD && *sym(d.defs[x as usize].name) == *name;
    let (mut core_p, mut std_p) = (None, None);
    for x in &d.defs {
        if x.cidx != NONE && x.kind == dk::MOD && *sym(x.name) == *b"rust_2024" && x.parent != NONE && named(x.parent, b"prelude") {
            let r = d.defs[x.parent as usize].parent;
            if r != NONE && d.defs[r as usize].parent == NONE && d.defs[r as usize].kind == dk::MOD {
                let rname = sym(d.defs[r as usize].name);
                if core_p.is_none() && *rname == *b"core" {
                    core_p = Some(x.cidx);
                } else if std_p.is_none() && *rname == *b"std" {
                    std_p = Some(x.cidx);
                }
                if core_p.is_some() && std_p.is_some() {
                    break;
                }
            }
        }
    }
    [core_p, std_p]
}

/// Module container -> traits in scope there (`Facts::scope_traits`).
pub type Scopes = FxMap<u32, Vec<u32>>;

/// Compile-time bitmask of def kinds that can own a checked body, initializer, discriminant, or signature anon const.
const BODY_OR_CONST_MASK: u32 = {
    const KINDS: [u32; 13] = [
        dk::FN, dk::ASSOC_FN, dk::CONST, dk::ASSOC_CONST, dk::STATIC, dk::VARIANT,
        dk::STRUCT, dk::ENUM, dk::UNION, dk::TY_ALIAS, dk::FIELD, dk::IMPL, dk::TRAIT,
    ];
    let mut m = 0u32;
    let mut i = 0;
    while i < KINDS.len() {
        assert!(KINDS[i] < 32);
        m |= 1u32 << KINDS[i];
        i += 1;
    }
    m
};

/// Whether a def of kind `kind` can own a checked body, initializer, discriminant or signature anon const.
#[inline]
fn has_checked_body_or_const(kind: u32) -> bool {
    kind < 32 && (BODY_OR_CONST_MASK >> kind) & 1 != 0
}

/// Every module that holds a fn, const, static, variant or type-level item (which may host checked bodies or signature
/// anon consts): the modules `Facts::scope_traits` covers (the demand-driven path: any body may be asked for later).
pub fn fn_modules(d: &Dump<'_>) -> FxSet<u32> {
    fn_modules_of(&d.defs)
}

fn fn_modules_of(defs: &[concorde_resolve::output::Def]) -> FxSet<u32> {
    // Coalesce contiguous runs of AST-ordered defs sharing the same module (cuts FxSet probes >50x).
    let mut out: FxSet<u32> = FxSet::with_capacity_and_hasher((defs.len() / 32).max(64), Default::default());
    let mut last = NONE;
    for x in defs {
        if x.module != NONE && x.module != last && has_checked_body_or_const(x.kind) {
            last = x.module;
            out.insert(last);
        }
    }
    out
}

/// What the traits in scope are made of, from the resolver's tables: each container's explicit trait entries and glob
/// targets (with their visibility), each crate's `#[prelude_import]` target, each module's crate and parent chain.
/// Built before the body records exist; the traits that the glob `use`s of blocks bring (`exported`) are read from it
/// once they do.
pub struct ScopeIndex {
    /// Container index -> `(trait_def, vis)` for explicit trait / trait-alias entries.
    explicit: Vec<Vec<(u32, u32)>>,
    /// Container index -> `(target_cidx, vis)` for glob imports.
    globs: Vec<Vec<(u32, u32)>>,
    prelude: FxMap<u32, u32>,
    /// Container index -> owning crate (`NONE` if unknown).
    crate_of_module: Vec<u32>,
    /// Crate -> root container index.
    crate_root: FxMap<u32, u32>,
    /// Container index -> enclosing module container index (`NONE` for crate roots).
    cont_parent: Vec<u32>,
}

/// Looks up the last `NS_TYPE` entry in container `c` naming `name` that resolves to a module, trait, or trait alias
/// directly in the resolver's sorted `(ekey, eval)` tables (identical to building a `FxMap` over `Resolved::entries()`
/// but zero-allocation and only invoked when a block has unresolved chained `use` aliases).
fn lookup_type_entry(
    ekey: &[u64],
    eval: &[u32],
    sym_bits: u32,
    defs: &[concorde_resolve::output::Def],
    c: u32,
    name: u32,
) -> Option<u32> {
    if sym_bits < 32 && (name as u64) >= (1u64 << sym_bits) {
        return None;
    }
    let key = ((c as u64) << (sym_bits + 2)) | ((NS_TYPE as u64) << sym_bits) | (name as u64);
    let first = ekey.partition_point(|&k| k < key);
    let mut found = None;
    for e in first..ekey.len() {
        if ekey[e] != key {
            break;
        }
        let rs = eval[e];
        if rs != 0 && rs != ABSENT && res::class(rs) == res::DEF {
            let dd = res::payload(rs);
            if defs.get(dd as usize).is_some_and(|def| matches!(def.kind, dk::MOD | dk::TRAIT | dk::TRAIT_ALIAS)) {
                found = Some(dd);
            }
        }
    }
    found
}

impl ScopeIndex {
    pub fn new(r: &Resolved, d: &Dump<'_>) -> ScopeIndex {
        let n_conts = r.n(slot::CONTS);
        let mut explicit: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_conts];
        let n_ent = r.n(slot::ENTRIES);
        let sh = r.params.sym_bits;
        let (ekey, eval, evis) = (r.ekey.as_slice(), r.eval.as_slice(), r.evis.as_slice());
        let defs = d.defs.as_slice();
        let scan_entries = |lo: usize, hi: usize| -> Vec<(usize, u32, u32)> {
            let mut hits = Vec::with_capacity((hi - lo) / 32);
            for e in lo..hi {
                let key = ekey[e];
                if ((key >> sh) & 3) as u32 != NS_TYPE {
                    continue;
                }
                let rs = eval[e];
                if rs == 0 || rs == ABSENT || res::class(rs) != res::DEF {
                    continue;
                }
                let dd = res::payload(rs);
                // A trait alias brings the traits it names (`Chk::new` puts them in scope).
                if let Some(def) = defs.get(dd as usize)
                    && matches!(def.kind, dk::TRAIT | dk::TRAIT_ALIAS)
                {
                    hits.push(((key >> (sh + 2)) as usize, dd, evis[e]));
                }
            }
            hits
        };
        let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
        let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
        if n_ent >= 32_768 && pieces > 1 {
            let per = n_ent.div_ceil(pieces);
            let scan_ref = &scan_entries;
            let parts = std::thread::scope(|sc| {
                let mut hs = Vec::with_capacity(pieces - 1);
                let mut last = Vec::new();
                for p in 0..pieces {
                    let lo = (p * per).min(n_ent);
                    let hi = ((p + 1) * per).min(n_ent);
                    if p + 1 == pieces {
                        last = scan_ref(lo, hi);
                    } else {
                        hs.push(sc.spawn(move || scan_ref(lo, hi)));
                    }
                }
                let mut parts: Vec<Vec<(usize, u32, u32)>> = hs.into_iter().map(|h| h.join().expect("scope_index entries")).collect();
                parts.push(last);
                parts
            });
            for hits in parts {
                for (cu, dd, vis) in hits {
                    if cu >= explicit.len() {
                        explicit.resize_with(cu + 1, Vec::new);
                    }
                    explicit[cu].push((dd, vis));
                }
            }
        } else {
            for e in 0..n_ent {
                let key = ekey[e];
                if ((key >> sh) & 3) as u32 != NS_TYPE {
                    continue;
                }
                let rs = eval[e];
                if rs == 0 || rs == ABSENT || res::class(rs) != res::DEF {
                    continue;
                }
                let dd = res::payload(rs);
                if let Some(def) = defs.get(dd as usize)
                    && matches!(def.kind, dk::TRAIT | dk::TRAIT_ALIAS)
                {
                    let cu = (key >> (sh + 2)) as usize;
                    if cu >= explicit.len() {
                        explicit.resize_with(cu + 1, Vec::new);
                    }
                    explicit[cu].push((dd, evis[e]));
                }
            }
        }
        let mut globs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_conts];
        let mut prelude: FxMap<u32, u32> = FxMap::default();
        let n_imp = r.n(slot::IMPORTS);
        let n_globs = r.n(slot::GLOBS);
        let (imp0, imp1) = (r.imp0.as_slice(), r.imp1.as_slice());
        let (gp_of_imp, cprelude, gtarget) = (r.gp_of_imp.as_slice(), r.cprelude.as_slice(), r.gtarget.as_slice());
        for k in 0..n_imp {
            let a = imp0[k];
            let flags = a[0];
            if flags & imp::GLOB == 0 {
                continue;
            }
            let b = imp1[k];
            let res0 = if flags & imp::PRELUDE != 0 {
                cprelude[b[3] as usize]
            } else {
                let gp = gp_of_imp[k] as usize;
                if gp < n_globs { gtarget[gp] } else { 0 }
            };
            if res0 == 0 || res0 == ABSENT {
                continue;
            }
            let target = res0 - 1;
            if flags & imp::PRELUDE != 0 {
                prelude.insert(b[3], target);
            } else {
                let cu = a[1] as usize;
                if cu >= globs.len() {
                    globs.resize_with(cu + 1, Vec::new);
                }
                globs[cu].push((target, a[2]));
            }
        }
        let mut crate_of_module: Vec<u32> = vec![NONE; n_conts];
        let mut crate_root: FxMap<u32, u32> = FxMap::default();
        for x in &d.defs {
            if x.cidx != NONE {
                let cu = x.cidx as usize;
                if cu >= crate_of_module.len() {
                    crate_of_module.resize(cu + 1, NONE);
                }
                crate_of_module[cu] = x.krate;
                if x.parent == NONE {
                    crate_root.insert(x.krate, x.cidx);
                }
            }
        }
        let cont_parent: Vec<u32> = r.cinfo.as_slice()[..n_conts].iter().map(|x| x[1]).collect();
        ScopeIndex { explicit, globs, prelude, crate_of_module, crate_root, cont_parent }
    }

    /// Looks up `name` in container `c` (and transitively through its glob imports) in the type namespace.
    #[allow(clippy::too_many_arguments)]
    fn lookup_type(
        &self,
        ekey: &[u64],
        eval: &[u32],
        sym_bits: u32,
        defs: &[concorde_resolve::output::Def],
        c: u32,
        name: u32,
        seen: &mut FxSet<u32>,
    ) -> Option<u32> {
        if !seen.insert(c) {
            return None;
        }
        if let Some(dd) = lookup_type_entry(ekey, eval, sym_bits, defs, c, name) {
            return Some(dd);
        }
        for &(g, _) in self.globs.get(c as usize).map_or(&[][..], Vec::as_slice) {
            if let Some(dd) = self.lookup_type(ekey, eval, sym_bits, defs, g, name, seen) {
                return Some(dd);
            }
        }
        None
    }

    /// Resolves block-local `use` leaves that `use_leaf_res` left unresolved because their leading segment names a
    /// `use` alias declared in an enclosing block (e.g. darling's `const _: () = { use ::darling as _darling; impl ..
    /// { fn .. { use _darling::autoref_specialization::{SpecFromMeta as _, SpecFromMetaAll as _}; .. } } }`).
    pub fn resolve_block_uses(&self, uses: &mut BlockUses, d: &Dump<'_>) {
        use concorde_syntax::ast::{E_BLOCK, F_GLOB, flags_of, kind_of};
        if uses.unresolved.is_empty() {
            return;
        }
        let (head, parent, size, payload) = (
            d.c.parsed.ast.head.as_slice(),
            d.c.parsed.ast.parent.as_slice(),
            d.c.parsed.ast.size.as_slice(),
            d.c.parsed.ast.payload.as_slice(),
        );
        let defs = d.defs.as_slice();
        let n_ent = d.r.n(slot::ENTRIES);
        let ekey = &d.r.ekey.as_slice()[..n_ent];
        let eval = d.r.eval.as_slice();
        let sym_bits = d.r.params.sym_bits;
        let mut alias_map: FxMap<(u32, u32), u32> =
            FxMap::with_capacity_and_hasher(uses.aliases.len(), Default::default());
        for &(blk, sym, cidx) in &uses.aliases {
            alias_map.entry((blk, sym)).or_insert(cidx);
        }
        let mut unresolved = std::mem::take(&mut uses.unresolved);
        // Outer blocks first so chained block-local aliases resolve in order.
        unresolved.sort_unstable_by_key(|x| x.1);
        let mut seen = FxSet::default();
        for (o, blk, leaf) in unresolved {
            let (segs, global) = use_tree_segs(leaf, head, parent, size, payload);
            if global || segs.is_empty() {
                continue;
            }
            let mut start_cidx = NONE;
            let mut q = blk;
            for _ in 0..128 {
                if q == NONE {
                    break;
                }
                if kind_of(head[q as usize]) == E_BLOCK
                    && let Some(&cidx) = alias_map.get(&(q, segs[0]))
                {
                    start_cidx = cidx;
                    break;
                }
                q = parent[q as usize];
            }
            if start_cidx == NONE {
                continue;
            }
            let h = head[leaf as usize];
            let is_glob = flags_of(h) & F_GLOB != 0;
            if segs.len() == 1 {
                if is_glob {
                    uses.globs.push((o, blk, start_cidx));
                }
                continue;
            }
            let mut cur_cidx = start_cidx;
            let mut target_def = NONE;
            for (idx, &seg) in segs[1..].iter().enumerate() {
                seen.clear();
                let Some(dd) = self.lookup_type(ekey, eval, sym_bits, defs, cur_cidx, seg, &mut seen) else {
                    target_def = NONE;
                    break;
                };
                if idx + 1 == segs.len() - 1 {
                    target_def = dd;
                } else {
                    cur_cidx = defs[dd as usize].cidx;
                    if cur_cidx == NONE {
                        target_def = NONE;
                        break;
                    }
                }
            }
            if target_def == NONE {
                continue;
            }
            let target = &defs[target_def as usize];
            if is_glob {
                if target.cidx != NONE {
                    uses.globs.push((o, blk, target.cidx));
                }
            } else {
                if matches!(target.kind, dk::TRAIT | dk::TRAIT_ALIAS) {
                    uses.traits.push((o, blk, target.id));
                }
                if target.cidx != NONE {
                    let alias = payload[leaf as usize];
                    if alias != concorde_lex::sym::UNDERSCORE {
                        let bound = if alias != NONE { alias } else { *segs.last().unwrap() };
                        alias_map.entry((blk, bound)).or_insert(target.cidx);
                    }
                }
            }
        }
    }

    /// Whether visibility `vis` (`PUBLIC` or restricting container) is accessible from module `from` (`NONE` matches
    /// `PUBLIC` only).
    #[inline]
    fn accessible(&self, vis: u32, from: u32) -> bool {
        if vis == PUBLIC {
            return true;
        }
        if from == NONE {
            return false;
        }
        if vis == from {
            return true;
        }
        let mut cur = self.cont_parent.get(from as usize).copied().unwrap_or(NONE);
        for _ in 0..63 {
            if cur == NONE {
                return false;
            }
            if cur == vis {
                return true;
            }
            cur = self.cont_parent.get(cur as usize).copied().unwrap_or(NONE);
        }
        false
    }

    /// Traits in container `c` visible to module `from` (reached through container `via`; `via == from` at the root):
    /// explicit entries and glob targets whose visibility permits both `from` and `via`, preventing private `use`s in
    /// sibling modules from leaking through `pub use sibling::*` (e.g. `bevy_pbr::render::mesh`'s private
    /// `use RelationshipSourceCollection;` leaking into `bevy_pbr::render::light` via `pub use mesh::*`).
    fn visible(&self, c: u32, via: u32, from: u32, seen: &mut FxSet<(u32, u32)>, out: &mut Vec<u32>) {
        if !seen.insert((c, via)) {
            return;
        }
        for &(dd, vis) in self.explicit.get(c as usize).map_or(&[][..], Vec::as_slice) {
            if self.accessible(vis, from) && (via == from || self.accessible(vis, via)) {
                out.push(dd);
            }
        }
        for &(g, gvis) in self.globs.get(c as usize).map_or(&[][..], Vec::as_slice) {
            if self.accessible(gvis, from) && (via == from || self.accessible(gvis, via)) {
                self.visible(g, c, from, seen, out);
            }
        }
    }

    /// Traits in scope in each module of `want`: explicit entries, glob targets, the crate prelude (crates with a
    /// `#[prelude_import]` glob apply it to every module; `preludes` are found by path).
    pub fn modules(&self, want: FxSet<u32>, d: &Dump<'_>, preludes: [Option<u32>; 2]) -> Scopes {
        let [core_prelude, std_prelude] = preludes;
        let mut seen = FxSet::default();
        let mut collect_one = |c: u32, from: u32| {
            let mut v = Vec::new();
            seen.clear();
            self.visible(c, from, from, &mut seen, &mut v);
            v.sort_unstable();
            v.dedup();
            v
        };
        let core_pre = core_prelude.map(|p| collect_one(p, NONE));
        let std_pre = std_prelude.map(|p| collect_one(p, NONE));
        let mut crate_pre: FxMap<u32, Vec<u32>> = FxMap::with_capacity_and_hasher(self.prelude.len(), Default::default());
        for (&kr, &p) in &self.prelude {
            let root = self.crate_root.get(&kr).copied().unwrap_or(NONE);
            crate_pre.insert(kr, collect_one(p, root));
        }
        // Pre-merge each crate's custom `#[prelude_import]` with `core_pre`/`std_pre` ONCE per crate into a flat
        // `Vec` indexed by `kr` so per-module work does 0 hash lookups and at most 1 linear merge (no temp `Vec`).
        let n_crates = d
            .c
            .specs
            .len()
            .max(self.crate_of_module.iter().copied().filter(|&kr| kr != NONE).map(|kr| kr as usize + 1).max().unwrap_or(0));
        let crate_combined_pre: Vec<Option<Vec<u32>>> = (0..n_crates)
            .map(|kr| {
                let cp = crate_pre.get(&(kr as u32)).map(Vec::as_slice);
                let is_ca = d.c.specs.get(kr).is_some_and(|c| c.name == "core" || c.name == "alloc");
                let pre = if is_ca { core_pre.as_deref() } else { std_pre.as_deref() };
                match (cp, pre) {
                    (None, None) => None,
                    (Some(a), None) | (None, Some(a)) => Some(a.to_vec()),
                    (Some(a), Some(b)) => Some(merge_sorted_unique(a, b)),
                }
            })
            .collect();
        let build_chunk = |mods: &[u32]| -> Vec<(u32, Vec<u32>)> {
            let mut local_seen = FxSet::default();
            let mut local_buf: Vec<u32> = Vec::with_capacity(32);
            let mut chunk_out = Vec::with_capacity(mods.len());
            for &m in mods {
                local_buf.clear();
                let mu = m as usize;
                // ~85–90% of modules have no glob imports: skip `local_seen` clear/hash probe completely.
                if self.globs.get(mu).is_none_or(Vec::is_empty) {
                    for &(dd, vis) in self.explicit.get(mu).map_or(&[][..], Vec::as_slice) {
                        if self.accessible(vis, m) {
                            local_buf.push(dd);
                        }
                    }
                } else {
                    local_seen.clear();
                    self.visible(m, m, m, &mut local_seen, &mut local_buf);
                }
                if local_buf.len() > 1 {
                    local_buf.sort_unstable();
                    local_buf.dedup();
                }
                let pre: Option<&[u32]> = self
                    .crate_of_module
                    .get(mu)
                    .copied()
                    .filter(|&kr| kr != NONE)
                    .and_then(|kr| crate_combined_pre.get(kr as usize))
                    .and_then(Option::as_deref);
                let set = match (local_buf.is_empty(), pre) {
                    (true, None) => Vec::new(),
                    (true, Some(p)) => p.to_vec(),
                    (false, None) => local_buf.clone(),
                    (false, Some(p)) => merge_sorted_unique(&local_buf, p),
                };
                chunk_out.push((m, set));
            }
            chunk_out
        };
        let cpu_threads = concorde_cpu::Capabilities::global().cpu_threads;
        let pieces = if cpu_threads <= 2 { 1 } else { cpu_threads.clamp(1, 4) };
        let want_vec: Vec<u32> = want.into_iter().collect();
        let mut out = Scopes::with_capacity_and_hasher(want_vec.len(), Default::default());
        for part in par_chunks(&want_vec, pieces, 1024, build_chunk) {
            out.extend(part);
        }
        out
    }

    /// The traits a block-local glob import `(from_module, target_cidx)` brings (visible from `from_module`, no prelude).
    pub fn exported(&self, globbed: &[(u32, u32)]) -> FxMap<(u32, u32), Vec<u32>> {
        let mut exported = FxMap::with_capacity_and_hasher(globbed.len(), Default::default());
        let mut seen = FxSet::default();
        for &(from, c) in globbed {
            if exported.contains_key(&(from, c)) {
                continue;
            }
            let mut set: Vec<u32> = vec![];
            seen.clear();
            self.visible(c, from, from, &mut seen, &mut set);
            set.sort_unstable();
            set.dedup();
            exported.insert((from, c), set);
        }
        exported
    }
}

/// Linear merge of two sorted, deduplicated `u32` slices into one sorted, deduplicated `Vec<u32>`.
fn merge_sorted_unique(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            out.push(x);
            i += 1;
        } else if y < x {
            out.push(y);
            j += 1;
        } else {
            out.push(x);
            i += 1;
            j += 1;
        }
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    } else if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
    out
}

/// Segment symbols of a `USE_TREE` leaf from its root tree down, and whether the root starts with `::`.
fn use_tree_segs(leaf: u32, head: &[u32], parent: &[u32], size: &[u32], payload: &[u32]) -> (Vec<u32>, bool) {
    use concorde_syntax::ast::{F_GLOB, F_GLOBAL, PATH_SEG, USE_TREE, flags_of, kind_of};
    let mut chain = Vec::with_capacity(4);
    let mut t = leaf;
    for _ in 0..16 {
        chain.push(t);
        let p = parent[t as usize];
        if p == NONE || kind_of(head[p as usize]) != USE_TREE {
            break;
        }
        t = p;
    }
    let global = flags_of(head[*chain.last().unwrap() as usize]) & F_GLOBAL != 0;
    let mut segs = Vec::with_capacity(4);
    for &tn in chain.iter().rev() {
        let end = tn + size[tn as usize];
        let mut c = tn + 1;
        while c < end && kind_of(head[c as usize]) == PATH_SEG {
            segs.push(payload[c as usize]);
            c += size[c as usize].max(1);
        }
    }
    if segs.len() >= 2
        && *segs.last().unwrap() == concorde_lex::sym::KW_SELF_LOWER
        && flags_of(head[leaf as usize]) & F_GLOB == 0
    {
        segs.pop();
    }
    (segs, global)
}

/// The traits that the `use`s of blocks bring into scope, by the def whose body holds the block and the block (its
/// arena node, the innermost `E_BLOCK` around the `use`): `(def, block, trait)` for a leaf that names a trait (also `as
/// _`), `(def, block, container)` for a glob. From the body resolver's records of `use` leaves (`World::bodies`).
#[derive(Default)]
pub struct BlockUses {
    pub traits: Vec<(u32, u32, u32)>,
    pub globs: Vec<(u32, u32, u32)>,
    /// `(block, bound_sym, target_cidx)` for resolved block `use`s naming containers (`use ::darling as _darling;`).
    pub aliases: Vec<(u32, u32, u32)>,
    /// `(owner_def, block, leaf_node)` for block `use` leaves unresolved by the body kernel (resolved via `ScopeIndex`).
    pub unresolved: Vec<(u32, u32, u32)>,
}

pub fn block_uses(br: Option<&concorde_resolve::bodies::BodyRes>, d: &Dump<'_>) -> BlockUses {
    use concorde_resolve::consts::pf;
    use concorde_syntax::ast::{E_BLOCK, F_GLOB, USE_TREE, flags_of, kind_of};
    let Some(br) = br else { return BlockUses::default() };
    let (head, parent, size, payload) = (
        d.c.parsed.ast.head.as_slice(),
        d.c.parsed.ast.parent.as_slice(),
        d.c.parsed.ast.size.as_slice(),
        d.c.parsed.ast.payload.as_slice(),
    );
    let defs = d.defs.as_slice();
    let br_ro = super::Ro(br);
    let def_of = |n: u32| {
        let i = defs.partition_point(|x| x.node < n);
        defs.get(i).filter(|x| x.node == n).map(|x| x.id)
    };
    let block_of = |n: u32, leaf: u32| {
        let mut q = n;
        for _ in 0..64 {
            q = parent[q as usize];
            if q == NONE || q <= leaf {
                return None;
            }
            if kind_of(head[q as usize]) == E_BLOCK {
                return Some(q);
            }
        }
        None
    };
    let scan = |range: std::ops::Range<usize>| -> BlockUses {
        let br = br_ro.0;
        let mut out = BlockUses::default();
        for t in range {
            let leaf = br.bodies[t];
            let mut owner = None;
            for r in br.of(t) {
                let h = head[r[0] as usize];
                if kind_of(h) != USE_TREE {
                    continue;
                }
                let Some(blk) = block_of(r[0], leaf) else { continue };
                if res::class(r[1]) != res::DEF || r[2] & (pf::REST_MASK | pf::UNRESOLVED) != 0 {
                    let Some(o) = *owner.get_or_insert_with(|| def_of(parent[leaf as usize])) else { continue };
                    out.unresolved.push((o, blk, r[0]));
                    continue;
                }
                let target = &defs[res::payload(r[1]) as usize];
                if flags_of(h) & F_GLOB != 0 {
                    if target.cidx != NONE
                        && let Some(o) = *owner.get_or_insert_with(|| def_of(parent[leaf as usize]))
                    {
                        out.globs.push((o, blk, target.cidx));
                    }
                } else {
                    if matches!(target.kind, dk::TRAIT | dk::TRAIT_ALIAS)
                        && let Some(o) = *owner.get_or_insert_with(|| def_of(parent[leaf as usize]))
                    {
                        out.traits.push((o, blk, target.id));
                    }
                    if target.cidx != NONE {
                        let alias = payload[r[0] as usize];
                        if alias != concorde_lex::sym::UNDERSCORE {
                            let bound = if alias != NONE {
                                Some(alias)
                            } else {
                                use_tree_segs(r[0], head, parent, size, payload).0.last().copied()
                            };
                            if let Some(b) = bound {
                                out.aliases.push((blk, b, target.cidx));
                            }
                        }
                    }
                }
            }
        }
        out
    };
    let n = br.bodies.len();
    const CHUNK: usize = 256;
    let threads = concorde_cpu::shared_pool().threads();
    if n < CHUNK * 2 || threads <= 1 {
        return scan(0..n);
    }
    let parts = super::bodies::par_index_on(false, n.div_ceil(CHUNK), threads, |ci| {
        scan(ci * CHUNK..((ci + 1) * CHUNK).min(n))
    });
    let mut out = BlockUses::default();
    for p in parts {
        out.traits.extend(p.traits);
        out.globs.extend(p.globs);
        out.aliases.extend(p.aliases);
        out.unresolved.extend(p.unresolved);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression for `bevy_pbr::render::light::remove_light_view_entities`:
    /// `mesh` has private `use RelationshipSourceCollection;` and private `use secret_prelude::*;`,
    /// `render` has `pub use mesh::*;`, crate root has `pub use render::*;`, and `light` has `use crate::*;`.
    /// `light` must see `mesh`'s `pub` / `pub(super)` / `pub(crate)` traits without leaking `mesh`'s private
    /// trait imports, while `mesh` and `mesh::tests` (`use super::*;`) still see them.
    #[test]
    fn scope_index_respects_visibility_across_glob_reexports() {
        // Containers: 0=crate root, 1=render, 2=mesh, 3=light, 4=secret_prelude, 5=mesh::tests
        let cont_parent = vec![NONE, 0, 1, 1, NONE, 2];
        let mut explicit: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 6];
        explicit[2] = vec![
            (100, 2),      // private `use RelationshipSourceCollection;`
            (102, PUBLIC), // `pub trait PubMeshTrait`
            (103, 1),      // `pub(super) trait SuperMeshTrait`
            (104, 0),      // `pub(crate) trait CrateMeshTrait`
        ];
        explicit[4] = vec![(101, PUBLIC)]; // `pub trait SecretTrait`

        let mut globs: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 6];
        globs[0] = vec![(1, PUBLIC)]; // `pub use render::*;`
        globs[1] = vec![(2, PUBLIC)]; // `pub use mesh::*;`
        globs[2] = vec![(4, 2)]; // private `use secret_prelude::*;`
        globs[3] = vec![(0, 3)]; // private `use crate::*;` in `light`
        globs[5] = vec![(2, 5)]; // private `use super::*;` in `mesh::tests`

        let ix = ScopeIndex {
            explicit,
            globs,
            prelude: FxMap::default(),
            crate_of_module: vec![NONE; 6],
            crate_root: FxMap::default(),
            cont_parent,
        };

        let visible_in = |m: u32| -> Vec<u32> {
            let mut seen = FxSet::default();
            let mut v = Vec::new();
            ix.visible(m, m, m, &mut seen, &mut v);
            v.sort_unstable();
            v.dedup();
            v
        };

        // Sibling `light` sees pub / pub(super) / pub(crate) traits from `mesh`, NOT private `use`s.
        assert_eq!(visible_in(3), vec![102, 103, 104]);
        // `mesh` itself and child `mesh::tests` (`use super::*;`) see everything in `mesh`.
        assert_eq!(visible_in(2), vec![100, 101, 102, 103, 104]);
        assert_eq!(visible_in(5), vec![100, 101, 102, 103, 104]);

        // Block-local globs respect the caller's module visibility too.
        let exp = ix.exported(&[(3, 2), (5, 2)]);
        assert_eq!(exp.get(&(3, 2)), Some(&vec![102, 103, 104]));
        assert_eq!(exp.get(&(5, 2)), Some(&vec![100, 101, 102, 103, 104]));
    }

    fn test_def(id: u32, kind: u32, module: u32) -> concorde_resolve::output::Def {
        concorde_resolve::output::Def {
            id,
            node: 0,
            kind,
            attrs: 0,
            name: 0,
            parent: NONE,
            module,
            cidx: NONE,
            krate: 0,
            vis: PUBLIC,
        }
    }

    #[test]
    fn fn_modules_includes_const_static_and_type_modules() {
        let defs = vec![
            test_def(0, dk::MOD, 0),
            test_def(0, dk::STATIC, 1),
            test_def(0, dk::CONST, 2),
            test_def(0, dk::VARIANT, 3),
            test_def(0, dk::STRUCT, 4),
            test_def(0, dk::FN, 5),
            test_def(0, dk::EXTERN_CRATE, 6),
        ];
        let mods = fn_modules_of(&defs);
        for m in [1, 2, 3, 4, 5] {
            assert!(mods.contains(&m), "module {m} must be in fn_modules");
        }
        assert!(!mods.contains(&0), "MOD-only container 0 should not be added");
        assert!(!mods.contains(&6), "EXTERN_CRATE-only container 6 should not be added");
    }

    #[test]
    fn lookup_type_entry_matches_entries_last_wins_and_filters_kinds() {
        let defs = vec![
            test_def(0, dk::MOD, 0),
            test_def(1, dk::TRAIT, 0),
            test_def(2, dk::STRUCT, 0),
            test_def(3, dk::TRAIT_ALIAS, 0),
        ];
        let sh = 12u32;
        let enc = |c: u32, ns: u32, name: u32| ((c as u64) << (sh + 2)) | ((ns as u64) << sh) | (name as u64);
        // Sorted (ekey, eval): container 1 has duplicate keys, non-NS_TYPE entries, ABSENT, and non-mod/trait defs.
        let rows = [
            (enc(1, NS_TYPE, 5), res::def(0)),  // mod 0
            (enc(1, NS_TYPE, 5), res::def(1)),  // trait 1 overrides mod 0 (last wins)
            (enc(1, NS_TYPE, 5), res::def(2)),  // struct 2 ignored (not MOD/TRAIT/TRAIT_ALIAS)
            (enc(1, NS_TYPE, 5), ABSENT),       // ABSENT ignored
            (enc(1, NS_TYPE, 6), res::def(2)),  // only struct -> None
            (enc(1, NS_TYPE, 7), res::def(3)),  // trait alias 3
            (enc(1, concorde_resolve::consts::NS_VALUE, 5), res::def(0)), // wrong ns
        ];
        let ekey: Vec<u64> = rows.iter().map(|r| r.0).collect();
        let eval: Vec<u32> = rows.iter().map(|r| r.1).collect();
        assert_eq!(lookup_type_entry(&ekey, &eval, sh, &defs, 1, 5), Some(1));
        assert_eq!(lookup_type_entry(&ekey, &eval, sh, &defs, 1, 6), None);
        assert_eq!(lookup_type_entry(&ekey, &eval, sh, &defs, 1, 7), Some(3));
        assert_eq!(lookup_type_entry(&ekey, &eval, sh, &defs, 2, 5), None);
        assert_eq!(lookup_type_entry(&ekey, &eval, sh, &defs, 1, NONE), None);
    }

    #[test]
    fn method_indices_shard_skips_trait_impl_methods_and_preserves_last_wins() {
        let def = |id: u32, kind: u32, parent: u32, name: u32| {
            let mut d = test_def(id, kind, 0);
            d.parent = parent;
            d.name = name;
            d
        };
        let defs = vec![
            def(0, dk::TRAIT, NONE, 1),     // trait T
            def(1, dk::IMPL, NONE, 0),      // inherent impl (simp=42)
            def(2, dk::IMPL, NONE, 0),      // trait impl for T (must NOT call has_self)
            def(3, dk::ASSOC_FN, 0, 10),    // T::a (has self)
            def(4, dk::ASSOC_FN, 1, 20),    // inh::b (has self)
            def(5, dk::ASSOC_FN, 1, 20),    // inh::b duplicate without self (last wins -> excluded!)
            def(6, dk::ASSOC_FN, 1, 30),    // inh::c (has self)
            def(7, dk::ASSOC_FN, 2, 10),    // trait impl method (must be skipped before has_self!)
        ];
        let impls = [(1, NONE, 42), (2, 0, 42)];
        let has_self_calls = std::cell::RefCell::new(Vec::new());
        let (by_name, inherent) = method_indices_shard(&defs, impls.into_iter(), 8, 0, 1, |id| {
            has_self_calls.borrow_mut().push(id);
            matches!(id, 3 | 4 | 6 | 7)
        });
        assert!(!has_self_calls.borrow().contains(&7), "trait-impl ASSOC_FN must be skipped before has_self");
        assert_eq!(by_name.get(&10), Some(&vec![(0, 3)]));
        assert!(inherent.get(&(42, 20)).is_none(), "last-wins non-self duplicate must shadow earlier self method");
        assert_eq!(inherent.get(&(42, 30)), Some(&vec![(1, 6)]));
    }

    #[test]
    fn propagate_unstable_traits_inherits_and_respects_overrides() {
        let def = |id: u32, kind: u32, parent: u32| {
            let mut d = test_def(id, kind, 0);
            d.parent = parent;
            d
        };
        let defs = vec![
            def(0, dk::TRAIT, NONE),     // unstable trait T ("feat_t")
            def(1, dk::ASSOC_FN, 0),     // inherits "feat_t"
            def(2, dk::ASSOC_FN, 0),     // explicit "feat_m" must win
            def(3, dk::IMPL, NONE),      // impl (not a trait!)
            def(4, dk::ASSOC_FN, 3),     // impl method must NOT inherit even if impl id is in map
            def(5, dk::TRAIT, NONE),     // stable trait S
            def(6, dk::ASSOC_FN, 5),     // stays stable
        ];
        let mut unstable: FxMap<u32, String> = FxMap::default();
        unstable.insert(0, "feat_t".into());
        unstable.insert(2, "feat_m".into());
        unstable.insert(3, "not_a_trait".into());
        propagate_unstable_traits(&defs, &mut unstable);
        assert_eq!(unstable.get(&1).map(String::as_str), Some("feat_t"));
        assert_eq!(unstable.get(&2).map(String::as_str), Some("feat_m"));
        assert!(!unstable.contains_key(&4));
        assert!(!unstable.contains_key(&6));
    }

    #[test]
    fn wave114_merge_sorted_unique_and_accessible_edge_cases() {
        assert_eq!(merge_sorted_unique(&[], &[]), Vec::<u32>::new());
        assert_eq!(merge_sorted_unique(&[1, 3, 5], &[]), vec![1, 3, 5]);
        assert_eq!(merge_sorted_unique(&[], &[2, 4]), vec![2, 4]);
        assert_eq!(merge_sorted_unique(&[1, 3, 5, 9], &[2, 3, 5, 7, 10]), vec![1, 2, 3, 5, 7, 9, 10]);

        let ix = ScopeIndex {
            explicit: vec![Vec::new(); 4],
            globs: vec![Vec::new(); 4],
            prelude: FxMap::default(),
            crate_of_module: vec![NONE; 4],
            crate_root: FxMap::default(),
            cont_parent: vec![NONE, 0, 1, 0],
        };
        assert!(ix.accessible(PUBLIC, NONE));
        assert!(!ix.accessible(2, NONE), "private visibility from NONE module must be false");
        assert!(ix.accessible(2, 2), "same-module visibility fast path");
        assert!(ix.accessible(0, 2), "grandparent visibility");
        assert!(!ix.accessible(3, 2), "sibling visibility denied");
    }

    #[test]
    fn wave131_kind_aux_attr_scan_exact() {
        use concorde_lex::TokenKind;
        let src = br#"#[inline(always)] /// doc
#[unstable(feature = "w131_feat", issue = "none")] #[allow(clippy::all)] fn foo()"#;
        let out = concorde_lex::cpu::CpuLexer::new(1)
            .lex_blocking(src, &[0, src.len() as u32])
            .expect("lex");
        let p = Toks { kind: out.kind(), aux: out.aux(), lo: out.lo(), hi: out.hi(), src };
        let unstable_sym = (0..out.symbol_count()).find(|&i| {
            let lo = out.sym_lo()[i];
            lo != u32::MAX && &src[lo as usize..out.sym_hi()[i] as usize] == b"unstable"
        }).map(|i| i as u32);
        assert!(unstable_sym.is_some());

        // Forward walk from token 0: skips `#[inline(always)]`, doc comment, matches `#[unstable]`, skips `#[allow]`.
        let mut t = 0usize;
        let mut toks = Vec::new();
        let mut feats = Vec::new();
        while t < out.token_count() {
            if p.is_doc(t) {
                t += 1;
                continue;
            }
            if !p.is_punct(t, b'#') {
                break;
            }
            let (next, is_unst) = skip_or_unstable_attr(p, t, out.token_count(), unstable_sym, &mut toks).unwrap();
            if is_unst {
                feats.push(unstable_feature(&toks).unwrap());
            }
            t = next;
        }
        assert_eq!(feats, vec!["w131_feat"]);
        assert_eq!(p.get(t), b"fn");

        // Backward walk from `fn` finds all three attributes in reverse order and identifies `#[unstable]`.
        let mut end = t;
        let mut back_hashes = 0usize;
        let mut back_feat = None;
        while end > 0 {
            if p.is_doc(end - 1) {
                end -= 1;
                continue;
            }
            if p.kind[end - 1] != TokenKind::CloseBracket as u8 {
                break;
            }
            let hash = attr_before(p, end).unwrap();
            back_hashes += 1;
            if p.kind[hash + 1] == TokenKind::OpenBracket as u8
                && p.kind[hash + 2] == TokenKind::Ident as u8
                && Some(p.aux[hash + 2]) == unstable_sym
                && attr_toks(p, hash, out.token_count(), &mut toks).is_some()
            {
                back_feat = unstable_feature(&toks);
            }
            end = hash;
        }
        assert_eq!(back_hashes, 3);
        assert_eq!(back_feat.as_deref(), Some("w131_feat"));
    }
}
