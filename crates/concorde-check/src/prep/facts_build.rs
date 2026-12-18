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
        param_index: FxMap::with_capacity_and_hasher(n / 8, Default::default()),
        param_defs: FxMap::with_capacity_and_hasher(n / 12, Default::default()),
        field_vis: FxMap::with_capacity_and_hasher(n / 8, Default::default()),
        ..Default::default()
    };
    let (head, size) = (d.c.parsed.ast.head.as_slice(), d.c.parsed.ast.size.as_slice());
    let defs_slice = d.defs.as_slice();
    let mut tuple_ctors: Vec<u32> = Vec::with_capacity(n / 32);
    let mut local_traits: Vec<(u32, u32)> = Vec::new();
    let has_self = std::thread::scope(|sc| {
        let hs = sc.spawn(move || has_self_all(defs_slice, head, size, ids_dense));
        for def in &d.defs {
            let id = def.id;
            if def.vis != PUBLIC
                && (def.kind == dk::FIELD
                    || (matches!(def.kind, dk::ASSOC_FN | dk::ASSOC_CONST)
                        && d.defs.get(def.parent as usize).is_some_and(|p| p.kind == dk::IMPL)))
                && let Some(&m) = cont_def.get(def.vis as usize).filter(|&&m| m != NONE)
            {
                f.field_vis.insert(id, m);
            }
            if def.kind == dk::TRAIT && def.parent != NONE {
                let p = d.defs[def.parent as usize];
                if matches!(p.kind, dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
                    local_traits.push((p.id, id));
                }
            }
            match def.kind {
                dk::STRUCT | dk::VARIANT if def.node != NONE => {
                    let fl = concorde_syntax::ast::flags_of(head[def.node as usize]);
                    // A struct or variant is tuple/named by its flags (variants: on the VARIANT node).
                    f.ctor[id as usize] = if fl & concorde_syntax::ast::F_TUPLE != 0 {
                        tuple_ctors.push(id);
                        1
                    } else if fl & concorde_syntax::ast::F_NAMED != 0 {
                        2
                    } else {
                        0
                    };
                }
                dk::FIELD if def.parent != NONE => f.fields.entry(def.parent).or_default().push(id),
                _ => {}
            }
            if def.kind == dk::VARIANT && def.parent != NONE {
                f.variants.entry(def.parent).or_default().push(id);
            }
            // Lifetime parameters of types and traits (`type_name` prints them as `'_`).
            if matches!(def.kind, dk::STRUCT | dk::ENUM | dk::UNION | dk::TRAIT) && def.node != NONE {
                let (mut ch, end) = (def.node + 1, def.node + size[def.node as usize]);
                while ch < end {
                    if concorde_syntax::ast::kind_of(head[ch as usize]) == concorde_syntax::ast::GENERICS {
                        let (mut g, gend) = (ch + 1, ch + size[ch as usize]);
                        let mut n = 0u8;
                        while g < gend {
                            n += (concorde_syntax::ast::kind_of(head[g as usize])
                                == concorde_syntax::ast::LIFETIME_PARAM) as u8;
                            g += size[g as usize].max(1);
                        }
                        if n > 0 {
                            f.lifetimes.insert(id, n);
                        }
                        break;
                    }
                    ch += size[ch as usize].max(1);
                }
            }
            if matches!(def.kind, dk::TY_PARAM | dk::CONST_PARAM) && def.parent != NONE {
                let p = def.parent;
                let pd = f.param_defs.entry(p).or_default();
                let pos = pd.len() as u32;
                pd.push(id);
                let (own, total) = generics(d, p);
                let own_off = total.saturating_sub(own);
                let self_off = (d.defs[p as usize].kind == dk::TRAIT) as u32;
                f.param_index.insert(id, own_off + self_off + pos);
                if def.kind == dk::CONST_PARAM {
                    f.const_params.entry(p).or_default().push(own_off + self_off + pos);
                    if def.node != NONE {
                        let (mut ch, end) = (def.node + 1, def.node + size[def.node as usize]);
                        while ch < end {
                            let kd = concorde_syntax::ast::kind_of(head[ch as usize]);
                            if (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd) {
                                if let Some(t) = d.out_of(ch) {
                                    f.const_param_ty.insert(id, t);
                                }
                                break;
                            }
                            ch += size[ch as usize].max(1);
                        }
                    }
                }
                if matches!(def.kind, dk::TY_PARAM | dk::CONST_PARAM)
                    && def.node != NONE
                    && concorde_syntax::ast::flags_of(head[def.node as usize]) & concorde_syntax::ast::F_HAS_DEFAULT != 0
                {
                    let (mut ch, end) = (def.node + 1, def.node + size[def.node as usize]);
                    let mut last = NONE;
                    while ch < end {
                        let kd = concorde_syntax::ast::kind_of(head[ch as usize]);
                        let is_default = if def.kind == dk::CONST_PARAM {
                            kd == concorde_syntax::ast::CONST_ARG
                        } else {
                            (concorde_syntax::ast::TY_PATH..=concorde_syntax::ast::TY_TYPEOF).contains(&kd)
                        };
                        if is_default {
                            last = ch;
                        }
                        ch += size[ch as usize].max(1);
                    }
                    if last != NONE
                        && let Some(t) = d.out_of(last)
                    {
                        f.param_default.insert(id, t);
                    }
                }
            }
        }
        hs.join().expect("has_self_all thread")
    });
    f.has_self = has_self;
    (f, tuple_ctors, local_traits)
}

type Parsed = concorde_resolve::harness::Parsed;

/// The tokens' source bytes (`Parsed::tok_text` without an allocation or a Metal call per token: the passes below read
/// every attribute token of every inherent method).
#[derive(Clone, Copy)]
struct Toks<'a> {
    lo: &'a [u32],
    hi: &'a [u32],
    src: &'a [u8],
}

impl<'a> Toks<'a> {
    fn new(p: &'a Parsed) -> Toks<'a> {
        Toks { lo: p.lex.lo.as_slice(), hi: p.lex.hi.as_slice(), src: p.src() }
    }

    /// The source bytes of token `t`.
    fn get(self, t: usize) -> &'a [u8] {
        &self.src[self.lo[t] as usize..self.hi[t] as usize]
    }
}

/// Whether token text `s` is a comment (doc comments are tokens).
fn is_comment(s: &[u8]) -> bool {
    s.starts_with(b"//") || s.starts_with(b"/*")
}

/// The token texts of the attribute group `#[ .. ]` / `#![ .. ]` that starts at token `t` (at `#`; an inner one starts
/// with `!`) into `out` (cleared first), and the token after it; `None` when `t` does not start one. At most 256
/// tokens.
fn attr_toks<'a>(p: Toks<'a>, t: usize, end: usize, out: &mut Vec<&'a [u8]>) -> Option<usize> {
    out.clear();
    if t >= end || p.get(t) != b"#" {
        return None;
    }
    let mut i = t + 1;
    if i < end && p.get(i) == b"!" {
        out.push(b"!");
        i += 1;
    }
    if i >= end || p.get(i) != b"[" {
        return None;
    }
    let mut depth = 0i32;
    while i < end && out.len() < 257 {
        let s = p.get(i);
        match s {
            b"[" | b"(" | b"{" => depth += 1,
            b"]" | b")" | b"}" => depth -= 1,
            _ => {}
        }
        out.push(s);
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
        match p.get(j) {
            b"]" | b")" | b"}" => depth += 1,
            b"[" | b"(" | b"{" => {
                depth -= 1;
                if depth == 0 {
                    open = Some(j);
                    break;
                }
            }
            _ => {}
        }
        if j == 0 {
            break;
        }
        j -= 1;
    }
    open.filter(|&o| o > 0 && p.get(o - 1) == b"#").map(|o| o - 1)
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
        if t < n_tok && is_comment(p.get(t)) {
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
        let prev = p.get(end - 1);
        if is_comment(prev) {
            end -= 1;
            continue;
        }
        if prev != b"]" {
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
/// outer `#[unstable(..)]` group. Returns `(next_tok, is_unstable)`.
fn skip_or_unstable_attr<'a>(p: Toks<'a>, t: usize, end: usize, out: &mut Vec<&'a [u8]>) -> Option<(usize, bool)> {
    if t >= end || p.get(t) != b"#" {
        return None;
    }
    let mut i = t + 1;
    let mut inner = false;
    if i < end && p.get(i) == b"!" {
        inner = true;
        i += 1;
    }
    if i >= end || p.get(i) != b"[" {
        return None;
    }
    if !inner && i + 1 < end && p.get(i + 1) == b"unstable" {
        return attr_toks(p, t, end, out).map(|next| (next, true));
    }
    let mut depth = 0i32;
    let limit = (i + 257 - inner as usize).min(end);
    while i < limit {
        match p.get(i) {
            b"[" | b"(" | b"{" => depth += 1,
            b"]" | b")" | b"}" => depth -= 1,
            _ => {}
        }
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
pub fn stability(d: &Dump<'_>) -> Stability {
    let mut f = Stability::default();
    let parsed = &d.c.parsed;
    let (p, n_tok, tok_lo) = (Toks::new(parsed), parsed.n_tokens(), parsed.ast.tok_lo.as_slice());
    let n_nodes = tok_lo.len();
    let sym = d.c.sym_bytes_fn();
    let legacy_sym = (0..d.c.sym_text_count()).find(|&s| *sym(s) == *b"rustc_legacy_const_generics").unwrap_or(NONE);
    let (head, size, payload) = (parsed.ast.head.as_slice(), parsed.ast.size.as_slice(), parsed.ast.payload.as_slice());
    let tok_hi = parsed.ast.tok_hi.as_slice();
    let all_defs = d.defs.as_slice();
    let scan_slice = |defs: &[concorde_resolve::output::Def]| -> (Vec<(u32, String)>, Vec<(u32, Vec<u32>)>) {
        let mut unst = Vec::new();
        let mut leg = Vec::new();
        let mut toks = Vec::with_capacity(64);
        for def in defs {
            if def.node == NONE || def.node as usize >= n_nodes {
                continue;
            }
            if matches!(def.kind, dk::ASSOC_FN | dk::TRAIT)
                && def.parent != NONE
                && (def.kind != dk::ASSOC_FN || matches!(all_defs[def.parent as usize].kind, dk::IMPL | dk::TRAIT))
            {
                let t0 = (tok_lo[def.node as usize] as usize).min(n_tok);
                let mut found: Option<String> = None;
                let mut t = t0;
                for _ in 0..512 {
                    if t >= n_tok {
                        break;
                    }
                    let tok = p.get(t);
                    match tok.first().copied() {
                        Some(b'/') if is_comment(tok) => {
                            t += 1;
                            continue;
                        }
                        Some(b'#') => {}
                        _ => break,
                    }
                    let Some((next, is_unstable)) = skip_or_unstable_attr(p, t, n_tok, &mut toks) else { break };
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
                    let prev = p.get(end - 1);
                    match prev.first().copied() {
                        Some(b'/') if is_comment(prev) => {
                            end -= 1;
                            continue;
                        }
                        Some(b']') if prev.len() == 1 => {}
                        _ => break,
                    }
                    let Some(hash) = attr_before(p, end) else { break };
                    if hash + 2 < n_tok
                        && p.get(hash + 1) == b"["
                        && p.get(hash + 2) == b"unstable"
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
        (unst, leg)
    };
    let pieces = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 4);
    let parts: Vec<(Vec<(u32, String)>, Vec<(u32, Vec<u32>)>)> = if d.defs.len() >= 4096 && pieces > 1 {
        let per = d.defs.len().div_ceil(pieces);
        let scan_ref = &scan_slice;
        std::thread::scope(|sc| {
            let mut it = d.defs.chunks(per);
            let first = it.next().unwrap();
            let hs: Vec<_> = it.map(|ch| sc.spawn(move || scan_ref(ch))).collect();
            let mut out = Vec::with_capacity(pieces);
            out.push(scan_ref(first));
            out.extend(hs.into_iter().map(|h| h.join().expect("stability chunk")));
            out
        })
    } else {
        vec![scan_slice(&d.defs)]
    };
    let total_unst: usize = parts.iter().map(|p| p.0.len()).sum();
    f.unstable = FxMap::with_capacity_and_hasher(total_unst + total_unst / 4, Default::default());
    let mut any_unstable_trait = false;
    for (unst, leg) in parts {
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
        for def in &d.defs {
            if def.kind == dk::ASSOC_FN
                && def.parent != NONE
                && !f.unstable.contains_key(&def.id)
                && let Some(ft) = f.unstable.get(&def.parent).cloned()
                && d.defs[def.parent as usize].kind == dk::TRAIT
            {
                f.unstable.insert(def.id, ft);
            }
        }
    }
    // Crate roots: the top modules (no parent); their node starts at the root file's first token.
    let mut n_crates = 0usize;
    let mut roots: Vec<(u32, u32)> = Vec::new();
    for x in &d.defs {
        let k1 = x.krate as usize + 1;
        if k1 > n_crates {
            n_crates = k1;
        }
        if x.parent == NONE && x.kind == dk::MOD && x.node != NONE {
            roots.push((x.krate, x.node));
        }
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
            if t < hi && is_comment(p.get(t)) {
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
    // map is the whole map's part for its parents.
    let shards = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 4) as u32;
    let inh_cap = n_impls / (2 * shards as usize) + 16;
    // The shards read the dump's def list and arrays only (`super::Ro`).
    let dr = super::Ro(d);
    let shard = move |s: u32| -> MethodIndices {
        // The whole wrapper moves in (a closure would capture only the field it names).
        let dump = dr;
        let d = dump.0;
        let mut assoc: FxMap<(u32, u32), u32> = FxMap::with_capacity_and_hasher(d.defs.len() / 32, Default::default());
        for def in &d.defs {
            if def.kind != dk::ASSOC_FN || def.parent == NONE || def.parent % shards != s {
                continue;
            }
            let pk = d.defs[def.parent as usize].kind;
            if pk == dk::TRAIT || pk == dk::IMPL {
                assoc.insert((def.parent, def.name & 0x7FFF_FFFF), def.id);
            }
        }
        let impls = (0..n_impls).map(|k| (r0[k][0], r0[k][1], r1[k][0])).filter(|i| i.0 % shards == s);
        let has_self = |x: u32| has_self_param(head, size, d.defs[x as usize].node);
        method_indices_of(impls, assoc.into_iter(), inh_cap, |x| d.defs[x as usize].kind, has_self)
    };
    let parts: Vec<MethodIndices> = if shards == 1 {
        vec![shard(0)]
    } else {
        std::thread::scope(|sc| {
            let hs: Vec<_> = (1..shards).map(|s| sc.spawn(move || shard(s))).collect();
            let first = shard(0);
            std::iter::once(first).chain(hs.into_iter().map(|h| h.join().expect("method index shard"))).collect()
        })
    };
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
    let by_cap: usize = parts.iter().map(|p| p.0.len()).sum();
    let inh_cap: usize = parts.iter().map(|p| p.1.len()).sum();
    let mut by_name: FxMap<u32, Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(by_cap, Default::default());
    let mut inherent: FxMap<(u32, u32), Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(inh_cap, Default::default());
    for (b, i) in parts {
        merge_sorted(&mut by_name, b);
        merge_sorted(&mut inherent, i);
    }
    for v in by_name.values_mut().chain(inherent.values_mut()) {
        if v.len() > 1 {
            v.sort_unstable();
        }
    }
    (by_name, inherent)
}

/// The method indices from the impl records (def, trait, simplified self type) and the associated fns (unsorted; the
/// caller merges shards and sorts once).
fn method_indices_of(
    impls: impl Iterator<Item = (u32, u32, u32)>,
    assoc: impl Iterator<Item = ((u32, u32), u32)>,
    inh_cap: usize,
    kind: impl Fn(u32) -> u32,
    has_self: impl Fn(u32) -> bool,
) -> MethodIndices {
    let mut by_name: FxMap<u32, Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(inh_cap / 2, Default::default());
    let mut inherent: FxMap<(u32, u32), Vec<(u32, u32)>> = FxMap::with_capacity_and_hasher(inh_cap, Default::default());
    let mut inh_simp: FxMap<u32, u32> = FxMap::with_capacity_and_hasher(inh_cap, Default::default());
    for (def, trait_def, simp) in impls {
        if trait_def == NONE && simp != u32::MAX && def != NONE {
            inh_simp.insert(def, simp);
        }
    }
    for ((parent, name), item) in assoc {
        if !has_self(item) {
            continue;
        }
        if kind(parent) == dk::TRAIT {
            by_name.entry(name).or_default().push((parent, item));
        } else if let Some(&simp) = inh_simp.get(&parent) {
            inherent.entry((simp, name)).or_default().push((parent, item));
        }
    }
    (by_name, inherent)
}

/// `Facts::has_self` of every def, in pieces on threads (a walk to the params of each of the 80k fns, random reads of
/// the arena; a def's slot is its id, which is its index when `ids_dense`, else on this thread).
fn has_self_all(defs: &[concorde_resolve::output::Def], head: &[u32], size: &[u32], ids_dense: bool) -> Vec<bool> {
    let pieces = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 4);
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
    let (mut ch, end) = (node + 1, node + size[node as usize]);
    while ch < end {
        if concorde_syntax::ast::kind_of(head[ch as usize]) == k::PARAMS {
            let first = ch + 1;
            return first < ch + size[ch as usize]
                && concorde_syntax::ast::kind_of(head[first as usize]) == k::SELF_PARAM;
        }
        ch += size[ch as usize].max(1);
    }
    false
}

/// The text of every symbol (`Facts::syms`).
pub fn sym_texts(c: &Corpus) -> Vec<String> {
    (0..c.sym_text_count()).map(|s| c.sym_text(s)).collect()
}

/// The containers of the crate preludes the traits in scope include: `core::prelude::rust_2024` (for `core` and
/// `alloc`) and `std::prelude::rust_2024`. A module's path is its chain of names (no override names a module), so
/// the chain is compared name by name and no path is made.
pub fn preludes(d: &Dump<'_>) -> [Option<u32>; 2] {
    let sym = d.c.sym_bytes_fn();
    let named = |x: u32, name: &[u8]| d.defs[x as usize].kind == dk::MOD && *sym(d.defs[x as usize].name) == *name;
    let cidx_of = |root: &[u8]| {
        d.defs
            .iter()
            .find(|x| {
                x.cidx != NONE && named(x.id, b"rust_2024") && x.parent != NONE && named(x.parent, b"prelude") && {
                    let r = d.defs[x.parent as usize].parent;
                    r != NONE && named(r, root) && d.defs[r as usize].parent == NONE
                }
            })
            .map(|x| x.cidx)
    };
    [cidx_of(b"core"), cidx_of(b"std")]
}

/// Module container -> traits in scope there (`Facts::scope_traits`).
pub type Scopes = FxMap<u32, Vec<u32>>;

/// Whether a def of kind `kind` can own a checked body, initializer, discriminant or signature anon const.
fn has_checked_body_or_const(kind: u32) -> bool {
    matches!(
        kind,
        dk::FN
            | dk::ASSOC_FN
            | dk::CONST
            | dk::ASSOC_CONST
            | dk::STATIC
            | dk::VARIANT
            | dk::STRUCT
            | dk::ENUM
            | dk::UNION
            | dk::TY_ALIAS
            | dk::FIELD
            | dk::IMPL
            | dk::TRAIT
    )
}

/// Every module that holds a fn, const, static, variant or type-level item (which may host checked bodies or signature
/// anon consts): the modules `Facts::scope_traits` covers (the demand-driven path: any body may be asked for later).
pub fn fn_modules(d: &Dump<'_>) -> FxSet<u32> {
    fn_modules_of(&d.defs)
}

fn fn_modules_of(defs: &[concorde_resolve::output::Def]) -> FxSet<u32> {
    defs.iter().filter(|x| has_checked_body_or_const(x.kind) && x.module != NONE).map(|x| x.module).collect()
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
            // A trait alias brings the traits it names (`Chk::new` puts them in scope).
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
    fn accessible(&self, vis: u32, from: u32) -> bool {
        if vis == PUBLIC {
            return true;
        }
        let mut cur = from;
        for _ in 0..64 {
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
        let is_core_alloc: Vec<bool> = d.c.specs.iter().map(|c| c.name == "core" || c.name == "alloc").collect();
        let build_chunk = |mods: &[u32]| -> Vec<(u32, Vec<u32>)> {
            let mut local_seen = FxSet::default();
            let mut chunk_out = Vec::with_capacity(mods.len());
            for &m in mods {
                let mut set: Vec<u32> = Vec::with_capacity(64);
                local_seen.clear();
                self.visible(m, m, m, &mut local_seen, &mut set);
                if let Some(kr) = self.crate_of_module.get(m as usize).copied().filter(|&kr| kr != NONE) {
                    if let Some(p) = crate_pre.get(&kr) {
                        set.extend_from_slice(p);
                    }
                    let pre = if is_core_alloc.get(kr as usize).copied().unwrap_or(false) {
                        &core_pre
                    } else {
                        &std_pre
                    };
                    if let Some(p) = pre {
                        set.extend_from_slice(p);
                    }
                }
                set.sort_unstable();
                set.dedup();
                chunk_out.push((m, set));
            }
            chunk_out
        };
        let pieces = concorde_cpu::Capabilities::global().cpu_threads.clamp(1, 4);
        let mut out = Scopes::with_capacity_and_hasher(want.len(), Default::default());
        if want.len() >= 1024 && pieces > 1 {
            let want_vec: Vec<u32> = want.into_iter().collect();
            let per = want_vec.len().div_ceil(pieces);
            let build_ref = &build_chunk;
            let parts: Vec<Vec<(u32, Vec<u32>)>> = std::thread::scope(|sc| {
                let mut it = want_vec.chunks(per);
                let first = it.next().unwrap();
                let hs: Vec<_> = it.map(|ch| sc.spawn(move || build_ref(ch))).collect();
                let mut res = Vec::with_capacity(pieces);
                res.push(build_ref(first));
                res.extend(hs.into_iter().map(|h| h.join().expect("scopes chunk")));
                res
            });
            for part in parts {
                for (m, set) in part {
                    out.insert(m, set);
                }
            }
        } else {
            let want_vec: Vec<u32> = want.into_iter().collect();
            for (m, set) in build_chunk(&want_vec) {
                out.insert(m, set);
            }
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

impl BlockUses {
    fn is_empty(&self) -> bool {
        self.traits.is_empty() && self.globs.is_empty() && self.aliases.is_empty() && self.unresolved.is_empty()
    }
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
    let pool = concorde_cpu::shared_pool();
    if n < CHUNK * 2 || pool.threads() <= 1 {
        return scan(0..n);
    }
    let n_chunks = n.div_ceil(CHUNK);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: std::sync::Mutex<Vec<(usize, BlockUses)>> = std::sync::Mutex::new(Vec::new());
    let scan_ref = &scan;
    pool.run_claimed(&|_| {
        let mut local: Vec<(usize, BlockUses)> = Vec::new();
        loop {
            let ci = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if ci >= n_chunks {
                break;
            }
            let lo = ci * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let got = scan_ref(lo..hi);
            if !got.is_empty() {
                local.push((ci, got));
            }
        }
        if !local.is_empty() {
            parts.lock().unwrap().extend(local);
        }
    });
    let mut parts = parts.into_inner().unwrap();
    parts.sort_unstable_by_key(|p| p.0);
    let mut out = BlockUses::default();
    for (_, p) in parts {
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

    /// Regression for `naga::keywords::wgsl::RESERVED_SET`: a module with only `static`/`const`/type items
    /// (zero `fn` items) must still be included in `fn_modules` so its traits/prelude are in `Facts::scope_traits`.
    #[test]
    fn fn_modules_includes_const_static_and_type_modules() {
        let mk = |kind: u32, module: u32| concorde_resolve::output::Def {
            id: 0,
            node: 0,
            kind,
            attrs: 0,
            name: 0,
            parent: NONE,
            module,
            cidx: NONE,
            krate: 0,
            vis: PUBLIC,
        };
        let defs = vec![
            mk(dk::MOD, 0),
            mk(dk::STATIC, 1),
            mk(dk::CONST, 2),
            mk(dk::VARIANT, 3),
            mk(dk::STRUCT, 4),
            mk(dk::FN, 5),
            mk(dk::EXTERN_CRATE, 6),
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
        let mk = |id: u32, kind: u32| concorde_resolve::output::Def {
            id,
            node: 0,
            kind,
            attrs: 0,
            name: 0,
            parent: NONE,
            module: 0,
            cidx: NONE,
            krate: 0,
            vis: PUBLIC,
        };
        let defs = vec![
            mk(0, dk::MOD),
            mk(1, dk::TRAIT),
            mk(2, dk::STRUCT),
            mk(3, dk::TRAIT_ALIAS),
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
}
