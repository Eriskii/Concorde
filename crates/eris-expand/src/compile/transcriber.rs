//! Transcriber groups to the straight-line `T_*` program. Literal tokens become `T_COPY` runs over the definition's
//! own tokens (split where the syntax context class changes), `$x` becomes `T_VAR`, `$( .. ) sep op` becomes
//! `T_REP .. T_REPEND` with the bindings that decide its length listed in `T_RV` words. Everything is relative, so
//! a repetition body can be compiled on its own and spliced.

use super::*;
use eris_lex::sym::KW_CRATE;

pub(crate) fn compile(cx: &mut Cx, prog: &mut Program, lo: usize, hi: usize) -> R<()> {
    let mut vars = vec![];
    let code = body(cx, lo, hi, &mut vars)?;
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

fn lookup(cx: &Cx, name: u32) -> Option<u32> {
    cx.bindings.iter().position(|b| b.name == name).map(|p| p as u32)
}

fn body(cx: &mut Cx, lo: usize, hi: usize, vars: &mut Vec<u32>) -> R<Vec<Ins>> {
    let t = cx.env.toks;
    let mut out: Vec<Ins> = vec![];
    let mut run: Option<Run> = None;
    let mut i = lo;
    while i < hi {
        if t.kind[i] == kind::PUNCT && t.aux[i] == b'$' as u32 && i + 1 < hi {
            let (k1, a1) = (t.kind[i + 1], t.aux[i + 1]);
            if k1 == kind::IDENT {
                if let Some(x) = lookup(cx, a1) {
                    flush(&mut out, &mut run);
                    let prefix = i + 3 < hi && cx.is_punct(i + 2, b':') && cx.is_punct(i + 3, b':');
                    out.push(ins(T_VAR, prefix as u32, x, 0, 0));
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
                let inner = body(cx, i + 2, close, &mut inner_vars)?;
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
        add(cx, &mut out, &mut run, i);
        i += 1;
    }
    flush(&mut out, &mut run);
    Ok(out)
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
            .then(|| lookup(cx, t.aux[i + 1]))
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
