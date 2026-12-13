//! `proc_macro::quote!` (`proc_macro_quote`). rustc runs `proc_macro::quote::quote` as a builtin proc macro; this is
//! that function ported to the expander's tokens: the quoted tokens become code that builds a `TokenStream` tree by
//! tree, `$x` interpolates `x` (`ToTokens`), `$$` is a `$`, and `$( .. ) sep *` repeats over the iterators named
//! inside (`proc_macro::ext`). Paths are `$crate::..` of `proc_macro` (the macro's crate). Quoted tokens get the
//! def site's span, which is rustc's context for them (rustc also keeps each token's place in the proc-macro crate).

use super::*;
use crate::driver::Expander;

fn is_punct(t: &Toks, i: usize, c: u8) -> bool {
    t.kind[i] == kind::PUNCT && t.aux[i] == c as u32
}

/// `$crate::ToTokens::to_tokens(&<what>, &mut ts);`
fn to_tokens(e: &mut Emit, what: &mut dyn FnMut(&mut Emit) -> Result<(), String>) -> Result<(), String> {
    e.crate_path(&["ToTokens", "to_tokens"]);
    e.open('(');
    e.punct('&', false);
    what(e)?;
    e.punct(',', false);
    e.punct('&', false);
    e.ident("mut");
    e.ident("ts");
    e.close(')');
    e.punct(';', false);
    Ok(())
}

/// The span of a quoted token: rustc's `quote_span` recovers the token's span in the proc-macro crate with the
/// def-site context (`span_recover_proc_macro_span`); here the expansion's def site itself.
fn quoted_span(e: &mut Emit) {
    e.crate_path(&["Span", "def_site"]);
    e.open('(');
    e.close(')');
}

fn char_lit(e: &mut Emit, c: char) {
    let text = match c {
        '\'' => "'\\''".to_string(),
        '\\' => "'\\\\'".to_string(),
        c => format!("'{c}'"),
    };
    e.lit(kind::LIT_CHAR, text.as_bytes());
}

/// `$crate::TokenTree::Punct($crate::Punct::new('c', $crate::Spacing::X))`
fn punct_tree(e: &mut Emit, c: char, joint: bool) {
    e.crate_path(&["TokenTree", "Punct"]);
    e.open('(');
    e.crate_path(&["Punct", "new"]);
    e.open('(');
    char_lit(e, c);
    e.punct(',', false);
    e.crate_path(&["Spacing", if joint { "Joint" } else { "Alone" }]);
    e.close(')');
    e.close(')');
}

/// `$crate::TokenTree::Ident($crate::Ident::new("name", span))`
fn ident_tree(e: &mut Emit, name: &str, raw: bool) {
    e.crate_path(&["TokenTree", "Ident"]);
    e.open('(');
    e.crate_path(&["Ident", if raw { "new_raw" } else { "new" }]);
    e.open('(');
    e.str_lit(name);
    e.punct(',', false);
    quoted_span(e);
    e.close(')');
    e.close(')');
}

/// `$crate::TokenTree::Literal({ let mut lit = "<text>".parse::<$crate::Literal>().unwrap(); lit.set_span(..); lit })`
fn lit_tree(e: &mut Emit, text: &str) {
    e.crate_path(&["TokenTree", "Literal"]);
    e.open('(');
    e.open('{');
    e.ident("let");
    e.ident("mut");
    e.ident("lit");
    e.punct('=', false);
    e.str_lit(text);
    e.punct('.', false);
    e.ident("parse");
    e.colons();
    e.punct('<', false);
    e.crate_path(&["Literal"]);
    e.punct('>', false);
    e.open('(');
    e.close(')');
    e.punct('.', false);
    e.ident("unwrap");
    e.open('(');
    e.close(')');
    e.punct(';', false);
    e.ident("lit");
    e.punct('.', false);
    e.ident("set_span");
    e.open('(');
    quoted_span(e);
    e.close(')');
    e.punct(';', false);
    e.ident("lit");
    e.close('}');
    e.close(')');
}

/// The `$ident`s of `lo..hi`, nested groups included, in order (`collect_meta_vars`).
fn meta_vars(t: &Toks, lo: usize, hi: usize) -> Vec<usize> {
    let mut v = vec![];
    let mut i = lo;
    while i < hi {
        if is_punct(t, i, b'$') && i + 1 < hi && t.kind[i + 1] == kind::IDENT {
            v.push(i + 1);
            i += 2;
            continue;
        }
        i += 1;
    }
    v
}

/// The code building the stream of `lo..hi`: `$crate::TokenStream::new()` when empty, else a block.
fn quote(e: &mut Emit, lo: usize, hi: usize) -> Result<(), String> {
    if lo >= hi {
        e.crate_path(&["TokenStream", "new"]);
        e.open('(');
        e.close(')');
        return Ok(());
    }
    e.open('{');
    e.ident("let");
    e.ident("mut");
    e.ident("ts");
    e.punct('=', false);
    e.crate_path(&["TokenStream", "new"]);
    e.open('(');
    e.close(')');
    e.punct(';', false);
    trees(e, lo, hi)?;
    e.ident("ts");
    e.close('}');
    Ok(())
}

/// One statement per tree of `lo..hi`.
fn trees(e: &mut Emit, lo: usize, hi: usize) -> Result<(), String> {
    let ex: &Expander = e.ex;
    let t = &ex.toks;
    let v = t.view();
    let mut i = lo;
    while i < hi {
        if is_punct(t, i, b'$') {
            let j = i + 1;
            if j >= hi {
                return Err("unexpected trailing `$` in `quote!`".into());
            }
            if kind::is_open(t.kind[j]) {
                let close = group_end(&v, j, hi);
                let (sep, next) = if close + 1 < hi && is_punct(t, close + 1, b'*') {
                    (None, close + 2)
                } else if close + 2 < hi && t.kind[close + 1] == kind::PUNCT && is_punct(t, close + 2, b'*') {
                    (char::from_u32(t.aux[close + 1]), close + 3)
                } else {
                    return Err("`$(...)` must be followed by `*` in `quote!`".into());
                };
                repetition(e, j + 1, close, sep)?;
                i = next;
                continue;
            }
            if t.kind[j] == kind::IDENT {
                to_tokens(e, &mut |e| {
                    e.copy(j, j + 1);
                    Ok(())
                })?;
                i = j + 1;
                continue;
            }
            if !is_punct(t, j, b'$') {
                return Err("`$` must be followed by an ident or `$` or a repetition group in `quote!`".into());
            }
            i = j;
        }
        let k = t.kind[i];
        let (fl, aux) = (t.flags[i], t.aux[i]);
        match k {
            kind::PUNCT => {
                let c = char::from_u32(aux).unwrap_or('?');
                to_tokens(e, &mut |e| {
                    punct_tree(e, c, fl & F_JOINT != 0);
                    Ok(())
                })?;
                i += 1;
            }
            _ if kind::is_open(k) => {
                let close = group_end(&v, i, hi);
                let d = match k {
                    kind::OPEN_PAREN if fl & F_INVIS != 0 => "None",
                    kind::OPEN_PAREN => "Parenthesis",
                    kind::OPEN_BRACKET => "Bracket",
                    _ => "Brace",
                };
                to_tokens(e, &mut |e| {
                    e.crate_path(&["TokenTree", "Group"]);
                    e.open('(');
                    e.crate_path(&["Group", "new"]);
                    e.open('(');
                    e.crate_path(&["Delimiter", d]);
                    e.punct(',', false);
                    quote(e, i + 1, close)?;
                    e.close(')');
                    e.close(')');
                    Ok(())
                })?;
                i = close + 1;
            }
            kind::IDENT => {
                let name = if aux == DOLLAR_CRATE { "$crate".to_string() } else { ex.sym_text(aux) };
                to_tokens(e, &mut |e| {
                    ident_tree(e, &name, fl & F_RAW != 0);
                    Ok(())
                })?;
                i += 1;
            }
            kind::LIFETIME => {
                let name = ex.sym_text(aux);
                to_tokens(e, &mut |e| {
                    punct_tree(e, '\'', true);
                    Ok(())
                })?;
                to_tokens(e, &mut |e| {
                    ident_tree(e, &name, fl & F_RAW != 0);
                    Ok(())
                })?;
                i += 1;
            }
            kind::DOC => {
                // `#[doc = ".."]` (`#![..]` for an inner one), as rustc hands a doc comment to a proc macro.
                let s = String::from_utf8_lossy(ex.src.text(t.lo[i], t.hi[i])).into_owned();
                let block = fl & concorde_lex::TokenFlags::DOC_BLOCK != 0;
                let body = if block { s.get(3..s.len().saturating_sub(2)) } else { s.get(3..) }.unwrap_or("");
                let mut lit = String::from("\"");
                for ch in body.chars() {
                    lit.extend(ch.escape_debug());
                }
                lit.push('"');
                to_tokens(e, &mut |e| {
                    punct_tree(e, '#', false);
                    Ok(())
                })?;
                if fl & concorde_lex::TokenFlags::DOC_INNER != 0 {
                    to_tokens(e, &mut |e| {
                        punct_tree(e, '!', false);
                        Ok(())
                    })?;
                }
                to_tokens(e, &mut |e| {
                    e.crate_path(&["TokenTree", "Group"]);
                    e.open('(');
                    e.crate_path(&["Group", "new"]);
                    e.open('(');
                    e.crate_path(&["Delimiter", "Bracket"]);
                    e.punct(',', false);
                    e.open('{');
                    e.ident("let");
                    e.ident("mut");
                    e.ident("ts");
                    e.punct('=', false);
                    e.crate_path(&["TokenStream", "new"]);
                    e.open('(');
                    e.close(')');
                    e.punct(';', false);
                    to_tokens(e, &mut |e| {
                        ident_tree(e, "doc", false);
                        Ok(())
                    })?;
                    to_tokens(e, &mut |e| {
                        punct_tree(e, '=', false);
                        Ok(())
                    })?;
                    to_tokens(e, &mut |e| {
                        lit_tree(e, &lit);
                        Ok(())
                    })?;
                    e.ident("ts");
                    e.close('}');
                    e.close(')');
                    e.close(')');
                    Ok(())
                })?;
                i += 1;
            }
            _ => {
                let text = String::from_utf8_lossy(ex.src.text(t.lo[i], t.hi[i])).into_owned();
                to_tokens(e, &mut |e| {
                    lit_tree(e, &text);
                    Ok(())
                })?;
                i += 1;
            }
        }
    }
    Ok(())
}

/// `$( lo..hi ) sep *`: a block that walks the iterators named inside, as `quote` does.
fn repetition(e: &mut Emit, lo: usize, hi: usize, sep: Option<char>) -> Result<(), String> {
    let ex: &Expander = e.ex;
    let vars = meta_vars(&ex.toks, lo, hi);
    e.open('{');
    // use $crate::ext::*;
    e.ident("use");
    e.crate_path(&["ext"]);
    e.colons();
    e.punct('*', false);
    e.punct(';', false);
    if sep.is_some() {
        // let mut _i = 0usize;
        e.ident("let");
        e.ident("mut");
        e.ident("_i");
        e.punct('=', false);
        e.lit(kind::LIT_INT, b"0usize");
        e.punct(';', false);
    }
    // let has_iter = $crate::ThereIsNoIteratorInRepetition;
    e.ident("let");
    e.ident("has_iter");
    e.punct('=', false);
    e.crate_path(&["ThereIsNoIteratorInRepetition"]);
    e.punct(';', false);
    for &v in &vars {
        // #[allow(unused_mut)] let (mut V, i) = V.quote_into_iter(); let has_iter = has_iter | i;
        e.ident("let");
        e.open('(');
        e.ident("mut");
        e.copy(v, v + 1);
        e.punct(',', false);
        e.ident("i");
        e.close(')');
        e.punct('=', false);
        e.copy(v, v + 1);
        e.punct('.', false);
        e.ident("quote_into_iter");
        e.open('(');
        e.close(')');
        e.punct(';', false);
        e.ident("let");
        e.ident("has_iter");
        e.punct('=', false);
        e.ident("has_iter");
        e.punct('|', false);
        e.ident("i");
        e.punct(';', false);
    }
    // let _: $crate::HasIterator = has_iter;
    e.ident("let");
    e.ident("_");
    e.punct(':', false);
    e.crate_path(&["HasIterator"]);
    e.punct('=', false);
    e.ident("has_iter");
    e.punct(';', false);
    e.ident("while");
    e.ident("true");
    e.open('{');
    for &v in &vars {
        // let V = match V.next() { Some(_x) => $crate::RepInterp(_x), None => break, };
        e.ident("let");
        e.copy(v, v + 1);
        e.punct('=', false);
        e.ident("match");
        e.copy(v, v + 1);
        e.punct('.', false);
        e.ident("next");
        e.open('(');
        e.close(')');
        e.open('{');
        e.ident("Some");
        e.open('(');
        e.ident("_x");
        e.close(')');
        e.punct('=', true);
        e.punct('>', false);
        e.crate_path(&["RepInterp"]);
        e.open('(');
        e.ident("_x");
        e.close(')');
        e.punct(',', false);
        e.ident("None");
        e.punct('=', true);
        e.punct('>', false);
        e.ident("break");
        e.punct(',', false);
        e.close('}');
        e.punct(';', false);
    }
    if let Some(c) = sep {
        // if _i > 0 { <sep>.to_tokens(&mut ts); } _i += 1;
        e.ident("if");
        e.ident("_i");
        e.punct('>', false);
        e.lit(kind::LIT_INT, b"0");
        e.open('{');
        to_tokens(e, &mut |e| {
            punct_tree(e, c, false);
            Ok(())
        })?;
        e.close('}');
        e.ident("_i");
        e.punct('+', true);
        e.punct('=', false);
        e.lit(kind::LIT_INT, b"1");
        e.punct(';', false);
    }
    to_tokens(e, &mut |e| quote(e, lo, hi))?;
    e.close('}');
    e.close('}');
    Ok(())
}

/// Plans `quote!` (`m`, called at `call`).
pub fn expand(ex: &Expander, p: &mut BuiltinPlan, m: u32, call: &Call) -> Result<(), String> {
    let mut e = Emit::new(ex, p, call, m);
    let (lo, hi) = call.args;
    quote(&mut e, lo, hi)
}
