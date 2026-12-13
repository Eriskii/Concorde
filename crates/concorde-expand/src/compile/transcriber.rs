//! Transcriber groups to the straight-line `T_*` program. Literal tokens become `T_COPY` runs over the definition's
//! own tokens (split where the syntax context class changes), `$x` becomes `T_VAR`, `$( .. ) sep op` becomes
//! `T_REP .. T_REPEND` with the bindings that decide its length listed in `T_RV` words. Everything is relative, so
//! a repetition body can be compiled on its own and spliced.

use super::*;
use concorde_lex::sym::*;

pub(crate) fn compile(cx: &mut Cx, prog: &mut Program, lo: usize, hi: usize) -> R<()> {
    let mut vars = vec![];
    // The top level of a template is an item list as far as deferral goes: an expansion in another position
    // runs the regions in place (`T_BODY` is a no-op unless the caller defers).
    let code = body(cx, lo, hi, &mut vars, true)?;
    prog.code.extend(code);
    prog.code.push(ins(T_END, 0, 0, 0, 0));
    Ok(())
}

struct Run {
    start: usize,
    len: usize,
    class: u32,
}

fn flush(out: &mut Vec<Ins>, run: &mut Option<Run>) {
    if let Some(r) = run.take() {
        out.push(ins(T_COPY, 0, r.start as u32, r.len as u32, r.class));
    }
}

fn add(cx: &mut Cx, out: &mut Vec<Ins>, run: &mut Option<Run>, i: usize) {
    if cx.env.toks.kind[i] == kind::DOC {
        // Doc comments are stripped before expansion; a run is split around one so tokens stay contiguous.
        flush(out, run);
        return;
    }
    let class = cx.class_of(i);
    if let Some(r) = run
        && r.start + r.len == i
        && r.class == class
    {
        r.len += 1;
        return;
    }
    flush(out, run);
    *run = Some(Run { start: i, len: 1, class });
}

/// The binding the identifier token `tok` names: the one of its symbol and syntax context (`Binding::ctx`), else
/// the one of its symbol (marks of a `#[rustc_macro_transparency = "transparent"]` macro are not modelled, and rustc
/// removes them before comparing: tests/ui `hygiene/macro-metavars-transparent.rs`).
fn lookup(cx: &Cx, tok: usize) -> Option<u32> {
    let t = cx.env.toks;
    let exact = cx.bindings.iter().position(|b| b.name == t.aux[tok] && b.ctx == t.ctx[tok]);
    exact.or_else(|| cx.bindings.iter().position(|b| b.name == t.aux[tok])).map(|p| p as u32)
}

/// What the last keywords of the current item say the next brace group is.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kw {
    None,
    /// After `fn`: the group is the body (unless it sits in generic arguments).
    Fn,
    /// After `impl`, `trait`, `mod` (and `extern "C"`): the group is an item list.
    Block,
    Extern,
    /// After `macro_rules` / `macro`: nothing in there is an item of this template.
    Macro,
}

fn body(cx: &mut Cx, lo: usize, hi: usize, vars: &mut Vec<u32>, items: bool) -> R<Vec<Ins>> {
    let t = cx.env.toks;
    let mut out: Vec<Ins> = vec![];
    let mut run: Option<Run> = None;
    let mut i = lo;
    let mut kw = Kw::None;
    // Tokens below this index are inside a group that is not scanned for items (parameters, attributes, generic
    // arguments, macro arguments, struct bodies).
    let mut skip_until = lo;
    while i < hi {
        if t.kind[i] == kind::PUNCT && t.aux[i] == b'$' as u32 && i + 1 < hi {
            let (k1, a1) = (t.kind[i + 1], t.aux[i + 1]);
            if k1 == kind::IDENT {
                if let Some(x) = lookup(cx, i + 1) {
                    flush(&mut out, &mut run);
                    let prefix = i + 3 < hi && cx.is_punct(i + 2, b':') && cx.is_punct(i + 3, b':');
                    // A `vis` before a closing delimiter or `;`, where no parsed code has one (`inner!($vis)`): an
                    // empty one stays an empty invisible group, which another macro's `$v:vis` matches (rustc's
                    // invisible group around every substituted fragment).
                    let group = cx.bindings[x as usize].frag == FK_VIS
                        && i + 2 < hi
                        && (kind::is_close(t.kind[i + 2]) || cx.is_punct(i + 2, b';'));
                    let mut fl = 0;
                    if prefix {
                        fl |= crate::plan::VF_PATH_PREFIX;
                    }
                    if group {
                        fl |= crate::plan::VF_EMPTY_GROUP;
                    }
                    if i + 2 < hi && cx.is_punct(i + 2, b'<') {
                        fl |= crate::plan::VF_LT_AFTER;
                    }
                    out.push(ins(T_VAR, fl, x, 0, 0));
                    vars.push(x);
                    i += 2;
                    continue;
                }
                if a1 == KW_CRATE && t.flags[i + 1] & F_RAW == 0 {
                    flush(&mut out, &mut run);
                    let class = cx.class_of(i + 1);
                    out.push(ins(T_CRATE, 0, class, (i + 1) as u32, 0));
                    i += 2;
                    continue;
                }
            } else if k1 == kind::OPEN_PAREN {
                let close = group_end(&cx.v(), i + 1, hi);
                if close >= hi {
                    return err(i + 1, "unbalanced repetition");
                }
                let (sep, _op, next) = cx.kleene(close, hi)?;
                flush(&mut out, &mut run);
                let mut inner_vars = vec![];
                let inner_items = items && kw == Kw::None && i >= skip_until;
                let inner = body(cx, i + 2, close, &mut inner_vars, inner_items)?;
                let mut uniq: Vec<u32> = vec![];
                for v in inner_vars {
                    if !uniq.contains(&v) {
                        uniq.push(v);
                    }
                    vars.push(v);
                }
                // Bits 0..15: context class of the separator; bits 16..: its glued length (`&&` is two tokens).
                let sep_class = sep.map_or(0, |s| cx.class_of(s) | (glue_len(&cx.v(), s, hi) as u32) << 16);
                let nv = uniq.len() as u32;
                let end = 1 + nv + inner.len() as u32;
                out.push(ins(T_REP, sep_class, end, sep.map_or(NONE, |s| s as u32), nv));
                out.extend(uniq.iter().map(|&v| ins(T_RV, 0, v, 0, 0)));
                let n_inner = inner.len() as u32;
                out.extend(inner);
                out.push(ins(T_REPEND, 0, n_inner, 0, 0));
                i = next;
                continue;
            } else if k1 == kind::OPEN_BRACE {
                let close = group_end(&cx.v(), i + 1, hi);
                if close >= hi {
                    return err(i + 1, "unbalanced metavariable expression");
                }
                flush(&mut out, &mut run);
                meta_expr(cx, &mut out, vars, i + 2, close)?;
                i = close + 1;
                continue;
            } else if k1 == kind::PUNCT && a1 == b'$' as u32 {
                // `$$` is a literal `$`.
                flush(&mut out, &mut run);
                add(cx, &mut out, &mut run, i + 1);
                i += 2;
                continue;
            }
        }
        if cx.strip_inert && items && i >= skip_until && is_inert_attr(cx, i, hi) {
            // The variables inside still count for the repetition they are in; their code is dropped.
            let close = group_end(&cx.v(), i + 1, hi);
            body(cx, i, close + 1, vars, false)?;
            i = close + 1;
            continue;
        }
        if items && i >= skip_until {
            match classify(cx, i, lo, hi, &mut kw) {
                Item::Plain => {}
                Item::Skip(end) => skip_until = end,
                Item::Body(close) => {
                    flush(&mut out, &mut run);
                    let inner = body(cx, i + 1, close, vars, false)?;
                    let (co, cc) = (cx.class_of(i), cx.class_of(close));
                    out.push(ins(T_BODY, co | cc << 12, inner.len() as u32 + 2, i as u32, close as u32));
                    out.push(ins(T_COPY, 0, i as u32, 1, co));
                    out.extend(inner);
                    out.push(ins(T_COPY, 0, close as u32, 1, cc));
                    kw = Kw::None;
                    i = close + 1;
                    continue;
                }
                Item::List(close) => {
                    add(cx, &mut out, &mut run, i);
                    flush(&mut out, &mut run);
                    let inner = body(cx, i + 1, close, vars, true)?;
                    out.extend(inner);
                    add(cx, &mut out, &mut run, close);
                    kw = Kw::None;
                    i = close + 1;
                    continue;
                }
            }
        }
        add(cx, &mut out, &mut run, i);
        i += 1;
    }
    flush(&mut out, &mut run);
    Ok(out)
}

/// Is token `i` the `#` of an outer attribute `#[name ..]` with an inert name?
fn is_inert_attr(cx: &Cx, i: usize, hi: usize) -> bool {
    let t = cx.env.toks;
    if i + 3 >= hi || !cx.is_punct(i, b'#') || t.kind[i + 1] != kind::OPEN_BRACKET || t.kind[i + 2] != kind::IDENT {
        return false;
    }
    let name = cx.env.syms.text(cx.env.src, t.aux[i + 2]);
    if !matches!(name, b"doc" | b"stable" | b"unstable" | b"rustc_const_stable" | b"rustc_const_unstable") {
        return false;
    }
    group_end(&cx.v(), i + 1, hi) < hi
}

enum Item {
    Plain,
    /// Do not classify tokens before this index.
    Skip(usize),
    /// The brace group closing at this index is a function body.
    Body(usize),
    /// The brace group closing at this index is an item list.
    List(usize),
}

/// Looks at the literal token `i` of an item-level stretch of a template (`lo..hi`) and says what it is. `kw` is the
/// state between tokens. Only certain cases are reported as bodies: a body is the first brace group after `fn` that
/// is not inside generic arguments, and it is not deferred if it holds a `${..}` metavariable expression, whose
/// values (new symbols, counts) are only available while the expansion runs.
fn classify(cx: &Cx, i: usize, lo: usize, hi: usize, kw: &mut Kw) -> Item {
    let t = cx.env.toks;
    let k = t.kind[i];
    let punct = |j: usize, c: u8| t.kind[j] == kind::PUNCT && t.aux[j] == c as u32;
    if k == kind::IDENT && t.flags[i] & F_RAW == 0 {
        match t.aux[i] {
            KW_FN if matches!(*kw, Kw::None | Kw::Extern) => *kw = Kw::Fn,
            KW_IMPL | KW_TRAIT | KW_MOD if *kw == Kw::None => *kw = Kw::Block,
            KW_EXTERN if *kw == Kw::None => *kw = Kw::Extern,
            KW_MACRO | MACRO_RULES => *kw = Kw::Macro,
            _ => {}
        }
        return Item::Plain;
    }
    if punct(i, b';') {
        *kw = Kw::None;
        return Item::Plain;
    }
    if !kind::is_open(k) {
        return Item::Plain;
    }
    let close = group_end(&cx.v(), i, hi);
    if close >= hi {
        return Item::Plain;
    }
    if k != kind::OPEN_BRACE {
        return Item::Skip(close + 1);
    }
    // `name! { .. }` and `macro_rules! name { .. }`: macro arguments are not items of this template.
    let ident = |j: usize| t.kind[j] == kind::IDENT;
    let macro_args = (i >= lo + 2 && punct(i - 1, b'!') && ident(i - 2))
        || (i >= lo + 3 && ident(i - 1) && punct(i - 2, b'!') && ident(i - 3));
    if macro_args {
        *kw = Kw::None;
        return Item::Skip(close + 1);
    }
    // A group in generic arguments (`Foo<{ N }>`) is neither.
    let in_generics =
        (i > lo && t.kind[i - 1] == kind::PUNCT && matches!(t.aux[i - 1] as u8, b'<' | b',' | b'=' | b':'))
            || (close + 1 < hi
                && t.kind[close + 1] == kind::PUNCT
                && matches!(t.aux[close + 1] as u8, b'>' | b',' | b'+' | b'=' | b':'));
    if in_generics {
        return Item::Skip(close + 1);
    }
    let meta_expr = (i + 1..close).any(|j| punct(j, b'$') && t.kind[j + 1] == kind::OPEN_BRACE);
    match *kw {
        Kw::Fn if !meta_expr => Item::Body(close),
        Kw::Block | Kw::Extern => Item::List(close),
        _ => {
            *kw = Kw::None;
            Item::Skip(close + 1)
        }
    }
}

/// `${name(args)}` with the contents of the braces at `lo..hi`.
fn meta_expr(cx: &mut Cx, out: &mut Vec<Ins>, vars: &mut Vec<u32>, lo: usize, hi: usize) -> R<()> {
    let t = cx.env.toks;
    if lo + 1 >= hi || t.kind[lo] != kind::IDENT || t.kind[lo + 1] != kind::OPEN_PAREN {
        return err(lo, "malformed metavariable expression");
    }
    let name = cx.env.syms.text(cx.env.src, t.aux[lo]).to_vec();
    let a_lo = lo + 2;
    let a_hi = group_end(&cx.v(), lo + 1, hi);
    let int_at = |cx: &Cx, i: usize| -> Option<u32> {
        (i < a_hi && t.kind[i] == kind::LIT_INT)
            .then(|| std::str::from_utf8(cx.env.src.text(t.lo[i], t.hi[i])).ok()?.parse().ok())
            .flatten()
    };
    let var_at = |cx: &Cx, i: usize| -> Option<u32> {
        (i + 1 < a_hi && t.kind[i] == kind::PUNCT && t.aux[i] == b'$' as u32 && t.kind[i + 1] == kind::IDENT)
            .then(|| lookup(cx, i + 1))
            .flatten()
    };
    match name.as_slice() {
        b"index" | b"len" => {
            let depth = if a_lo < a_hi {
                int_at(cx, a_lo).ok_or_else(|| CompileError { tok: a_lo, msg: "bad depth".into() })?
            } else {
                0
            };
            out.push(ins(if name == b"index" { T_IDX } else { T_LEN }, 0, depth, 0, 0));
        }
        b"count" => {
            let x = var_at(cx, a_lo)
                .ok_or_else(|| CompileError { tok: a_lo, msg: "count of an unknown variable".into() })?;
            let depth =
                if a_lo + 2 < a_hi && cx.is_punct(a_lo + 2, b',') { int_at(cx, a_lo + 3).unwrap_or(0) } else { 0 };
            out.push(ins(T_COUNT, 0, x, depth, 0));
        }
        b"ignore" => {
            let x = var_at(cx, a_lo)
                .ok_or_else(|| CompileError { tok: a_lo, msg: "ignore of an unknown variable".into() })?;
            vars.push(x);
        }
        b"concat" => {
            let mut j = a_lo;
            while j + 1 < a_hi {
                if let Some(x) = var_at(cx, j) {
                    vars.push(x);
                }
                j += 1;
            }
            let class = cx.class_of(a_lo);
            out.push(ins(T_CONCAT, 0, a_lo as u32, (a_hi - a_lo) as u32, class));
        }
        _ => return err(lo, "unknown metavariable expression"),
    }
    Ok(())
}
