//! The builtin derives: `#[derive(..)]` and `#[derive_const(..)]` on a struct, enum or union emit `impl` items.
//!
//! Which derives to run comes from the attributes (after `cfg_attr`), which impls to write from the item's tree. The
//! impls are generated as Rust text (`gen.rs`), lexed into the token buffer with the expansion's context (so
//! `__self_0` cannot clash with user names), and parsed like any other expansion output. Paths into the library
//! are `$crate::..` of the crate that defines the builtin, as rustc's def-site hygiene gives them.

mod batch;
mod impls;

pub(crate) use batch::{Gen, generate_with_custom};

use crate::arena::{NONE, k};
use crate::builtins::*;
use crate::driver::Expander;
use crate::print::{push_token, space_between, tokens_to_string};
use crate::tok::*;

/// Formats tokens `lo..hi` of `item` for derive text generation, resolving any macro-transcribed `$crate` token
/// (`DOLLAR_CRATE`) to `crate` (same crate) or `::<dep>` (defining crate) so the re-lexed derive impl parses cleanly.
fn derive_tokens_to_string(ex: &Expander, item: usize, lo: usize, hi: usize) -> String {
    let t = &ex.toks;
    if !(lo..hi).any(|i| t.kind[i] == kind::IDENT && t.aux[i] == DOLLAR_CRATE) {
        return tokens_to_string(t, &ex.src, &ex.syms, lo, hi);
    }
    let item_crate = ex.crate_of(item as u32);
    let mut s = String::new();
    let mut prev: Option<usize> = None;
    for i in lo..hi {
        if t.flags[i] & F_INVIS != 0 || t.kind[i] == kind::DOC {
            continue;
        }
        if let Some(p) = prev
            && space_between(t, &ex.src, &ex.syms, p, i)
        {
            s.push(' ');
        }
        if t.kind[i] == kind::IDENT && t.aux[i] == DOLLAR_CRATE {
            match ex.dollar_crate_of(i as u32) {
                None => s.push_str("crate"),
                Some(tc) if tc == item_crate => s.push_str("crate"),
                Some(tc) => {
                    let dep = ex
                        .crates
                        .get(item_crate as usize)
                        .and_then(|c| c.deps.iter().find_map(|(n, id)| (*id == tc).then_some(n.as_str())))
                        .or_else(|| ex.crates.get(tc as usize).map(|c| c.name.as_str()));
                    if let Some(name) = dep {
                        s.push_str("::");
                        s.push_str(name);
                    } else {
                        s.push_str("crate");
                    }
                }
            }
        } else {
            push_token(&mut s, t, &ex.src, &ex.syms, i);
        }
        prev = Some(i);
    }
    s
}

/// One field of a struct or variant.
pub struct FieldInfo {
    pub name: Option<String>,
    /// The field's type as written (its last non-attribute, non-default child's tokens).
    pub ty: String,
    /// Optional default field value expression (`field: Ty = expr`, nightly `default_field_values`).
    pub default: Option<String>,
}

pub struct VariantInfo {
    pub name: String,
    pub named: bool,
    pub tuple: bool,
    pub fields: Vec<FieldInfo>,
    pub is_default: bool,
}

pub struct ItemInfo {
    pub name: String,
    pub is_enum: bool,
    pub is_union: bool,
    /// `<'a, T: Bound, const N: usize>` declarations without defaults, as written (empty when there are none).
    pub params: Vec<String>,
    /// For each type parameter (in order): its name; derive bounds are added to these.
    pub type_params: Vec<String>,
    /// Arguments: `'a`, `T`, `N`.
    pub args: Vec<String>,
    /// Existing where predicates, one per entry.
    pub where_preds: Vec<String>,
    /// Types of the form `T::Name` (T a type parameter) found in field types, one entry per occurrence.
    pub projections: Vec<String>,
    /// A struct is a single variant with the struct's name.
    pub variants: Vec<VariantInfo>,
    /// `#[repr(packed)]` (or `packed(N)`): derives read the fields by copying them out, never through references.
    pub packed: bool,
    /// The target type of `#[coerce_shared(Target)]` (`derive(CoerceShared)`), as written.
    pub coerce_shared: Option<String>,
    /// The type parameter marked `#[pointee]` (`derive(CoercePointee)`).
    pub pointee: Option<String>,
}

pub(crate) const DEFAULT_CRATE_MARKER: &str = "__concorde_crate";
pub(crate) const DEFAULT_BODY_MARKER: &str = "__concorde_body";

impl ItemInfo {
    fn mentions(&self, needle: &str) -> bool {
        self.name.contains(needle)
            || self.params.iter().any(|s| s.contains(needle))
            || self.args.iter().any(|s| s.contains(needle))
            || self.where_preds.iter().any(|s| s.contains(needle))
            || self.projections.iter().any(|s| s.contains(needle))
            || self.coerce_shared.as_deref().is_some_and(|s| s.contains(needle))
            || self.pointee.as_deref().is_some_and(|s| s.contains(needle))
            || self.variants.iter().any(|v| {
                v.name.contains(needle)
                    || v.fields.iter().any(|f| {
                        f.name.as_deref().is_some_and(|s| s.contains(needle))
                            || f.ty.contains(needle)
                            || f.default.as_deref().is_some_and(|s| s.contains(needle))
                    })
            })
    }

    /// Returns `base` (zero-alloc fast path) unless user text in `self` already mentions `base`, in which case
    /// picks a fresh `{base}_{k}` identifier that cannot collide with any user name, generic, or field type.
    pub(crate) fn fresh_marker(&self, base: &'static str) -> std::borrow::Cow<'static, str> {
        if !self.mentions(base) {
            return std::borrow::Cow::Borrowed(base);
        }
        let mut k = 0u32;
        loop {
            let cand = format!("{base}_{k}");
            if !self.mentions(&cand) {
                return std::borrow::Cow::Owned(cand);
            }
            k += 1;
        }
    }
}

/// Which parts of [`ItemInfo`] the caller actually consumes (`generate_with_custom` in deferred-body mode only needs
/// header clauses + `#[default]` variant presence; `derive_body_texts` only needs variants/fields without field types
/// or header clauses).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ItemInfoNeed {
    /// Collect `params`, `args`, `where_preds`, `projections`, `coerce_shared`, `pointee`.
    pub header_clauses: bool,
    /// Collect full `variants` and `fields` (names/counts).
    pub variants: bool,
    /// Format each field's type string (needed only by `#[derive(From)]`).
    pub field_tys: bool,
    /// Format each field's default initializer string (needed only by `#[derive(Default)]` body generation).
    pub field_defaults: bool,
    /// When `!variants`, still check whether an enum has a live `#[default]` variant (for `#[derive(Default)]`).
    pub check_enum_default: bool,
}

fn ty_params_text(ex: &Expander, item: usize, g: usize, info: &mut ItemInfo, header_clauses: bool) {
    let a = &ex.arena;
    for p in a.children(g) {
        if ex.is_dead(p) {
            continue;
        }
        let pk = a.kind(p);
        if !header_clauses {
            if pk == k::TYPE_PARAM {
                info.type_params.push(ex.sym_text(a.payload[p]));
            }
            continue;
        }
        let (lo, hi) = (a.tok_lo[p] as usize, a.tok_hi[p] as usize);
        // The declaration without outer attributes and without a default (`= ..` at depth 0).
        let mut start = lo;
        for c in a.children(p) {
            if a.kind(c) == k::ATTR {
                start = a.tok_hi[c] as usize;
            }
        }
        // Outside generic arguments too: petgraph's `Null: Nullable<Wrapped = E> = Option<E>`.
        let mut end = hi;
        let mut i = start;
        let mut angle = 0u32;
        let punct = |i: usize, c: u8| ex.toks.kind[i] == kind::PUNCT && ex.toks.aux[i] == c as u32;
        while i < hi {
            if kind::is_open(ex.toks.kind[i]) {
                i = group_end(&ex.toks.view(), i, hi) + 1;
                continue;
            }
            if punct(i, b'<') {
                angle += 1;
            } else if punct(i, b'>') && !(i > start && punct(i - 1, b'-')) {
                angle = angle.saturating_sub(1);
            } else if punct(i, b'=') && angle == 0 {
                end = i;
                break;
            }
            i += 1;
        }
        let text = derive_tokens_to_string(ex, item, start, end);
        let name = ex.sym_text(a.payload[p]);
        match pk {
            k::LIFETIME_PARAM => {
                info.params.push(text);
                info.args.push(format!("'{name}"));
            }
            k::TYPE_PARAM => {
                // `#[pointee]` (`derive(CoercePointee)`) marks the parameter the pointer unsizes.
                if a.children(p).any(|c| a.kind(c) == k::ATTR && ex.syms.text(&ex.src, a.payload[c]) == b"pointee") {
                    info.pointee = Some(name.clone());
                }
                info.params.push(text);
                info.args.push(name.clone());
                info.type_params.push(name);
            }
            _ => {
                info.params.push(text);
                info.args.push(name);
            }
        }
    }
}

/// `T::Name` (and GAT `T::Name<Args>`, chained `T::Name<Args>::Sub`) occurrences in field types below `f`.
fn projections(ex: &Expander, item: usize, f: usize, tparams: &[String], out: &mut Vec<String>) {
    if tparams.is_empty() {
        return;
    }
    let a = &ex.arena;
    let t = &ex.toks;
    let is_p = |i: usize, ch: u8| t.kind[i] == kind::PUNCT && t.aux[i] == ch as u32;
    let is_c2 = |i: usize, hi: usize| i + 1 < hi && is_p(i, b':') && is_p(i + 1, b':');
    for c in a.children(f) {
        if a.kind(c) != k::FIELD || ex.is_dead(c) {
            continue;
        }
        // Scan only the field's type subtree (skipping attributes, field name, and the `:` separator) and reject
        // `::T::Name` / `foo::T::Name` by checking for two colons (`::`) before `i`, not one (`:` in `field: T::A`).
        let Some(ty) = a.children(c).filter(|&x| a.kind(x) != k::ATTR && a.kind(x) != k::CONST_INIT).last() else {
            continue;
        };
        let (lo, hi) = (a.tok_lo[ty] as usize, a.tok_hi[ty] as usize);
        for i in lo..hi.saturating_sub(3) {
            if t.kind[i] == kind::IDENT && is_c2(i + 1, hi) && t.kind[i + 3] == kind::IDENT {
                let bytes = ex.syms.text(&ex.src, t.aux[i]);
                let preceded_by_path_sep = i >= lo + 2 && is_c2(i - 2, hi);
                if let Some(tp) = tparams.iter().find(|tp| tp.as_bytes() == bytes)
                    && !preceded_by_path_sep
                {
                    let mut end = i + 4;
                    loop {
                        let g = if end + 2 < hi && is_c2(end, hi) && is_p(end + 2, b'<') { end + 2 } else { end };
                        if g < hi && is_p(g, b'<') {
                            let mut depth = 0u32;
                            let mut j = g;
                            while j < hi {
                                if kind::is_open(t.kind[j]) {
                                    j = group_end(&t.view(), j, hi) + 1;
                                    continue;
                                }
                                if is_p(j, b'<') {
                                    depth += 1;
                                } else if is_p(j, b'>') && !(j > g && is_p(j - 1, b'-')) {
                                    depth -= 1;
                                    if depth == 0 {
                                        end = j + 1;
                                        break;
                                    }
                                }
                                j += 1;
                            }
                        }
                        if end + 2 < hi && is_c2(end, hi) && t.kind[end + 2] == kind::IDENT {
                            end += 3;
                            continue;
                        }
                        break;
                    }
                    let proj = if end == i + 4 {
                        format!("{tp}::{}", ex.sym_text(t.aux[i + 3]))
                    } else {
                        format!("{tp}::{}{}", ex.sym_text(t.aux[i + 3]), derive_tokens_to_string(ex, item, i + 4, end))
                    };
                    if !out.contains(&proj) {
                        out.push(proj);
                    }
                }
            }
        }
    }
}

/// The text of an identifier in generated code: a keyword's name was written raw (`r#struct`), and is again.
/// (Debug strings take the name without `r#`: `name_str`.)
fn ident_text(ex: &Expander, sym: u32) -> String {
    let t = ex.sym_text(sym);
    let plain = matches!(t.as_str(), "self" | "Self" | "super" | "crate" | "_");
    if crate::frag::reserved(sym) && !plain { format!("r#{t}") } else { t }
}

/// A name as Debug prints it (rustc's derive uses the identifier's name, without `r#`).
pub fn name_str(name: &str) -> &str {
    name.strip_prefix("r#").unwrap_or(name)
}

/// Whether attribute token list `lo..hi` activates a bare `#[default]` attribute (directly or through active
/// `cfg_attr(pred, ...)` wrappers, recursively).
fn attr_list_has_default(ex: &Expander, cr: usize, lo: usize, hi: usize) -> bool {
    let t = &ex.toks;
    for (mut a, mut b) in split_commas(t, lo, hi) {
        while a + 2 <= b
            && t.kind[a] == kind::OPEN_PAREN
            && t.flags[a] & F_INVIS != 0
            && group_end(&t.view(), a, b) == b - 1
        {
            a += 1;
            b -= 1;
        }
        if a >= b || t.kind[a] != kind::IDENT {
            continue;
        }
        let name = ex.syms.text(&ex.src, t.aux[a]);
        if name == b"default" && a + 1 == b {
            return true;
        }
        if name == b"cfg_attr" && a + 1 < b && kind::is_open(t.kind[a + 1]) {
            let end = group_end(&t.view(), a + 1, b);
            let parts = split_commas(t, a + 2, end);
            if parts.len() >= 2 {
                let cx = crate::cfg::CfgCx { t, src: &ex.src, syms: &ex.syms };
                if cx.eval(&ex.crates[cr].cfg, parts[0].0, parts[0].1).unwrap_or(false)
                    && parts[1..].iter().any(|&(pa, pb)| attr_list_has_default(ex, cr, pa, pb))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Whether enum variant node `v` carries `#[default]` directly or through an active `#[cfg_attr(pred, default)]`.
fn variant_is_default(ex: &Expander, item: usize, v: usize) -> bool {
    let a = &ex.arena;
    let t = &ex.toks;
    let cr = ex.crate_of(item as u32) as usize;
    a.children(v).any(|x| {
        if a.kind(x) != k::ATTR {
            return false;
        }
        let name = ex.syms.text(&ex.src, a.payload[x]);
        if name == b"default" {
            return true;
        }
        if name == b"cfg_attr" {
            let (lo, hi) = (a.tok_lo[x] as usize, a.tok_hi[x] as usize);
            if let Some(open) = (lo..hi).find(|&i| t.kind[i] == kind::OPEN_BRACKET) {
                let close = group_end(&t.view(), open, hi);
                return attr_list_has_default(ex, cr, open + 1, close);
            }
        }
        false
    })
}

fn fields_of(ex: &Expander, item: usize, f: usize, need_tys: bool, need_defaults: bool) -> Vec<FieldInfo> {
    let a = &ex.arena;
    a.children(f)
        .filter(|&c| a.kind(c) == k::FIELD && !ex.is_dead(c))
        .map(|c| {
            let ty = if need_tys {
                a.children(c)
                    .filter(|&x| a.kind(x) != k::ATTR && a.kind(x) != k::CONST_INIT)
                    .last()
                    .map(|t| derive_tokens_to_string(ex, item, a.tok_lo[t] as usize, a.tok_hi[t] as usize))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let default = if need_defaults {
                a.children(c)
                    .find(|&x| a.kind(x) == k::CONST_INIT)
                    .map(|d| derive_tokens_to_string(ex, item, a.tok_lo[d] as usize, a.tok_hi[d] as usize))
            } else {
                None
            };
            FieldInfo { name: (a.payload[c] != NONE).then(|| ident_text(ex, a.payload[c])), ty, default }
        })
        .collect()
}

pub(crate) fn item_info_with(ex: &Expander, item: usize, need: ItemInfoNeed) -> ItemInfo {
    let a = &ex.arena;
    let kd = a.kind(item);
    let mut info = ItemInfo {
        name: ident_text(ex, a.payload[item]),
        is_enum: kd == k::ENUM,
        is_union: kd == k::UNION,
        params: vec![],
        type_params: vec![],
        args: vec![],
        where_preds: vec![],
        projections: vec![],
        variants: vec![],
        packed: false,
        coerce_shared: None,
        pointee: None,
    };
    for c in a.children(item) {
        match a.kind(c) {
            k::ATTR if !ex.is_dead(c) => {
                let aname = ex.syms.text(&ex.src, a.payload[c]);
                if need.variants && aname == b"repr" {
                    let (lo, hi) = (a.tok_lo[c] as usize, (a.tok_hi[c] as usize).min(ex.toks.len()));
                    info.packed |= (lo..hi)
                        .any(|i| ex.toks.kind[i] == kind::IDENT && ex.syms.text(&ex.src, ex.toks.aux[i]) == b"packed");
                } else if need.header_clauses && aname == b"coerce_shared" {
                    let text = derive_tokens_to_string(ex, item, a.tok_lo[c] as usize, a.tok_hi[c] as usize);
                    if let (Some(l), Some(r)) = (text.find('('), text.rfind(')'))
                        && l < r
                    {
                        info.coerce_shared = Some(text[l + 1..r].trim().to_string());
                    }
                }
            }
            k::GENERICS => ty_params_text(ex, item, c, &mut info, need.header_clauses),
            k::WHERE if need.header_clauses => {
                for p in a.children(c) {
                    if !ex.is_dead(p) {
                        info.where_preds.push(derive_tokens_to_string(
                            ex,
                            item,
                            a.tok_lo[p] as usize,
                            a.tok_hi[p] as usize,
                        ));
                    }
                }
            }
            k::FIELDS if kd != k::ENUM => {
                if need.variants {
                    let fl = a.flags(item);
                    info.variants.push(VariantInfo {
                        name: info.name.clone(),
                        named: fl & (1 << 10) != 0,
                        tuple: fl & (1 << 11) != 0,
                        fields: fields_of(ex, item, c, need.field_tys, need.field_defaults),
                        is_default: false,
                    });
                }
                if need.header_clauses {
                    projections(ex, item, c, &info.type_params, &mut info.projections);
                }
            }
            k::VARIANT => {
                if ex.is_dead(c) {
                    continue;
                }
                if need.variants {
                    let fl = a.flags(c);
                    let fnode = a.children(c).find(|&x| a.kind(x) == k::FIELDS);
                    let fields = fnode
                        .map(|f| fields_of(ex, item, f, need.field_tys, need.field_defaults))
                        .unwrap_or_default();
                    let is_default = variant_is_default(ex, item, c);
                    if need.header_clauses
                        && let Some(f) = fnode
                    {
                        projections(ex, item, f, &info.type_params, &mut info.projections);
                    }
                    info.variants.push(VariantInfo {
                        name: ident_text(ex, a.payload[c]),
                        named: fl & (1 << 10) != 0,
                        tuple: fl & (1 << 11) != 0,
                        fields,
                        is_default,
                    });
                } else {
                    if need.header_clauses && !info.type_params.is_empty()
                        && let Some(f) = a.children(c).find(|&x| a.kind(x) == k::FIELDS)
                    {
                        projections(ex, item, f, &info.type_params, &mut info.projections);
                    }
                    if need.check_enum_default && info.variants.is_empty() && variant_is_default(ex, item, c) {
                        info.variants.push(VariantInfo {
                            name: String::new(),
                            named: false,
                            tuple: false,
                            fields: vec![],
                            is_default: true,
                        });
                    }
                }
            }
            _ => {}
        }
    }
    if kd == k::STRUCT && info.variants.is_empty() {
        info.variants.push(VariantInfo {
            name: info.name.clone(),
            named: false,
            tuple: false,
            fields: vec![],
            is_default: false,
        });
    }
    info
}

/// The derive names of `#[derive(..)]` / `#[derive_const(..)]` among the effective attributes: `(name, const)`.
pub(crate) fn derive_list(ex: &Expander, item: usize) -> Vec<(String, bool)> {
    let mut out = vec![];
    for (lo, hi) in ex.effective_attrs(item) {
        let t = &ex.toks;
        let Some(name) = ex.derive_head(lo, hi) else { continue };
        let is_const = t.aux[name] == ex.names.derive_const;
        for (a, b) in split_commas(t, name + 2, hi - 1) {
            if let Some(last) = (a..b).rev().find(|&i| t.kind[i] == kind::IDENT) {
                out.push((ex.sym_text(t.aux[last]), is_const));
            }
        }
    }
    out
}
