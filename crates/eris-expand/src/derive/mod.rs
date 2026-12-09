//! The builtin derives: `#[derive(..)]` and `#[derive_const(..)]` on a struct, enum or union emit `impl` items.
//!
//! Which derives to run comes from the attributes (after `cfg_attr`), which impls to write from the item's tree. The
//! impls are generated as Rust text (`gen.rs`), lexed into the token buffer with the expansion's context (so
//! `__self_0` cannot clash with user names), and parsed like any other expansion output. Paths into the library
//! are `$crate::..` of the crate that defines the builtin, as rustc's def-site hygiene gives them.

mod impls;

use crate::arena::{NONE, k};
use crate::builtins::*;
use crate::driver::Expander;
use crate::print::tokens_to_string;
use crate::tok::*;

/// One field of a struct or variant.
pub struct FieldInfo {
    pub name: Option<String>,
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
}

fn ty_params_text(ex: &Expander, g: usize, info: &mut ItemInfo) {
    let a = &ex.arena;
    for p in a.children(g) {
        if ex.is_dead(p) {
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
        let mut end = hi;
        let mut i = start;
        while i < hi {
            if kind::is_open(ex.toks.kind[i]) {
                i = group_end(&ex.toks.view(), i, hi) + 1;
                continue;
            }
            if ex.toks.kind[i] == kind::PUNCT && ex.toks.aux[i] == b'=' as u32 {
                end = i;
                break;
            }
            i += 1;
        }
        let text = tokens_to_string(&ex.toks, &ex.src, &ex.syms, start, end);
        let name = ex.sym_text(a.payload[p]);
        match a.kind(p) {
            k::LIFETIME_PARAM => {
                info.params.push(text);
                info.args.push(format!("'{name}"));
            }
            k::TYPE_PARAM => {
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

/// `T::Name` occurrences in the types of the fields below `f` (T among `tparams`).
fn projections(ex: &Expander, f: usize, tparams: &[String], out: &mut Vec<String>) {
    let a = &ex.arena;
    let t = &ex.toks;
    for c in a.children(f) {
        if a.kind(c) != k::FIELD || ex.is_dead(c) {
            continue;
        }
        let (lo, hi) = (a.tok_lo[c] as usize, a.tok_hi[c] as usize);
        for i in lo..hi.saturating_sub(3) {
            if t.kind[i] == kind::IDENT
                && t.kind[i + 1] == kind::PUNCT
                && t.aux[i + 1] == b':' as u32
                && t.aux[i + 2] == b':' as u32
                && t.kind[i + 3] == kind::IDENT
            {
                let name = ex.sym_text(t.aux[i]);
                if tparams.contains(&name)
                    && (i == lo || !(t.kind[i - 1] == kind::PUNCT && t.aux[i - 1] == b':' as u32))
                {
                    out.push(format!("{name}::{}", ex.sym_text(t.aux[i + 3])));
                }
            }
        }
    }
}

fn fields_of(ex: &Expander, f: usize) -> Vec<FieldInfo> {
    let a = &ex.arena;
    a.children(f)
        .filter(|&c| a.kind(c) == k::FIELD && !ex.is_dead(c))
        .map(|c| FieldInfo { name: (a.payload[c] != NONE).then(|| ex.sym_text(a.payload[c])) })
        .collect()
}

pub fn item_info(ex: &Expander, item: usize) -> ItemInfo {
    let a = &ex.arena;
    let kd = a.kind(item);
    let mut info = ItemInfo {
        name: ex.sym_text(a.payload[item]),
        is_enum: kd == k::ENUM,
        is_union: kd == k::UNION,
        params: vec![],
        type_params: vec![],
        args: vec![],
        where_preds: vec![],
        projections: vec![],
        variants: vec![],
    };
    for c in a.children(item) {
        match a.kind(c) {
            k::GENERICS => ty_params_text(ex, c, &mut info),
            k::WHERE => {
                for p in a.children(c) {
                    if !ex.is_dead(p) {
                        info.where_preds.push(tokens_to_string(
                            &ex.toks,
                            &ex.src,
                            &ex.syms,
                            a.tok_lo[p] as usize,
                            a.tok_hi[p] as usize,
                        ));
                    }
                }
            }
            k::FIELDS if kd != k::ENUM => {
                let fl = a.flags(item);
                info.variants.push(VariantInfo {
                    name: info.name.clone(),
                    named: fl & (1 << 10) != 0,
                    tuple: fl & (1 << 11) != 0,
                    fields: fields_of(ex, c),
                    is_default: false,
                });
                projections(ex, c, &info.type_params.clone(), &mut info.projections);
            }
            k::VARIANT => {
                let fl = a.flags(c);
                let fields =
                    a.children(c).find(|&x| a.kind(x) == k::FIELDS).map(|f| fields_of(ex, f)).unwrap_or_default();
                let is_default = a.children(c).any(|x| a.kind(x) == k::ATTR && ex.sym_text(a.payload[x]) == "default");
                if let Some(f) = a.children(c).find(|&x| a.kind(x) == k::FIELDS) {
                    projections(ex, f, &info.type_params.clone(), &mut info.projections);
                }
                if !ex.is_dead(c) {
                    info.variants.push(VariantInfo {
                        name: ex.sym_text(a.payload[c]),
                        named: fl & (1 << 10) != 0,
                        tuple: fl & (1 << 11) != 0,
                        fields,
                        is_default,
                    });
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
fn derive_list(ex: &Expander, item: usize) -> Vec<(String, bool)> {
    let mut out = vec![];
    for (lo, hi) in ex.effective_attrs(item) {
        let t = &ex.toks;
        if t.kind[lo] != kind::IDENT
            || (t.aux[lo] != ex.names.derive && t.aux[lo] != ex.names.derive_const)
            || lo + 1 >= hi
        {
            continue;
        }
        let is_const = t.aux[lo] == ex.names.derive_const;
        for (a, b) in split_commas(t, lo + 2, hi - 1) {
            if let Some(last) = (a..b).rev().find(|&i| t.kind[i] == kind::IDENT) {
                out.push((ex.sym_text(t.aux[last]), is_const));
            }
        }
    }
    out
}

/// Lexes `text` and appends its tokens (identifiers get `ctx`; `__eris_crate` becomes `$crate`).
fn append_text(ex: &mut Expander, text: &str, ctx: u32) -> Result<(), String> {
    let (lo, hi) = ex.add_synth_source(text.as_bytes())?;
    let crate_sym = ex.syms.find(&ex.src, b"__eris_crate");
    for i in lo..hi {
        ex.toks.ctx[i] = ctx;
        if ex.toks.kind[i] == kind::IDENT && Some(ex.toks.aux[i]) == crate_sym {
            ex.toks.aux[i] = DOLLAR_CRATE;
        }
    }
    Ok(())
}

/// Appends the impls of the derives of `item` to the token buffer.
pub fn expand_derives(ex: &mut Expander, item: u32) -> Result<(), String> {
    let list = derive_list(ex, item as usize);
    if list.is_empty() {
        return Ok(());
    }
    let info = item_info(ex, item as usize);
    // The derive macros are builtins defined in core; their crate is the one `$crate` means.
    let macro_id = ex.macros.iter().position(|m| m.builtin == BI_CLONE).unwrap_or(0) as u32;
    let call_tok = ex.arena.tok_lo[item as usize];
    let call_ctx = ex.toks.ctx[call_tok as usize];
    let (_, ctx) = ex.hyg.begin(macro_id, crate::hygiene::TRANSP_SEMI, &[0], call_tok, call_ctx);
    let mut text = String::new();
    for (name, is_const) in &list {
        let has_copy = list.iter().any(|(n, _)| n == "Copy");
        match impls::derive(&info, name, *is_const, has_copy) {
            Some(s) => text.push_str(&s),
            None => return Err(format!("cannot find derive macro `{name}` in this scope")),
        }
    }
    append_text(ex, &text, ctx)
}
