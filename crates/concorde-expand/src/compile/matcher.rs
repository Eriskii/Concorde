//! Matcher groups to the NFA (`M_*` ops). Repetitions become the usual Thompson loops; each iteration starts with
//! `M_ITER` so the capture log records where iterations begin.

use super::*;

pub(crate) fn compile(cx: &mut Cx, prog: &mut Program, lo: usize, hi: usize) -> R<()> {
    let mut reps = vec![];
    seq(cx, prog, lo, hi, &mut reps)?;
    prog.code.push(ins(M_END, 0, 0, 0, 0));
    let start = prog.arms.len();
    let _ = start;
    Ok(())
}

/// The matcher of an attribute or derive rule: its argument matcher `args` and its body matcher `body` as two groups,
/// a parenthesized one and a braced one, which the normalized input `( args ) { item }` gives.
pub(crate) fn compile_tagged(cx: &mut Cx, prog: &mut Program, args: (usize, usize), body: (usize, usize)) -> R<()> {
    let mut reps = vec![];
    for (d, (lo, hi)) in [(0, args), (2, body)] {
        prog.code.push(ins(M_OPEN, 0, d, 0, 0));
        seq(cx, prog, lo, hi, &mut reps)?;
        prog.code.push(ins(M_CLOSE, 0, d, 0, 0));
    }
    prog.code.push(ins(M_END, 0, 0, 0, 0));
    Ok(())
}

fn pc(prog: &Program) -> u32 {
    prog.code.len() as u32
}

fn emit_token(cx: &Cx, prog: &mut Program, i: usize) -> usize {
    let t = cx.env.toks;
    let g = glue_len(&cx.v(), i, t.len());
    match t.kind[i] {
        kind::IDENT => prog.code.push(ins(M_TOKI, 0, t.aux[i], (t.flags[i] & F_RAW != 0) as u32, 0)),
        kind::LIFETIME => prog.code.push(ins(M_TOKLT, 0, t.aux[i], 0, 0)),
        kind::PUNCT => {
            let c = |k: usize| if k < g { t.aux[i + k] } else { 0 };
            prog.code.push(ins(M_TOKP, 0, c(0), g as u32, c(1) | c(2) << 8));
        }
        _ => prog.code.push(ins(M_TOKL, 0, i as u32, 0, 0)),
    }
    g
}

fn seq(cx: &mut Cx, prog: &mut Program, mut i: usize, hi: usize, reps: &mut Vec<u8>) -> R<()> {
    let t = cx.env.toks;
    while i < hi {
        let k = t.kind[i];
        if k == kind::DOC {
            i += 1;
            continue;
        }
        if k == kind::PUNCT && t.aux[i] == b'$' as u32 && i + 1 < hi {
            if t.kind[i + 1] == kind::IDENT && i + 3 < hi && cx.is_punct(i + 2, b':') && t.kind[i + 3] == kind::IDENT {
                let frag = cx.frag_kind(i + 3)?;
                let (name, ctx) = (t.aux[i + 1], t.ctx[i + 1]);
                if cx.bindings.iter().any(|b| b.name == name && b.ctx == ctx) {
                    return err(i + 1, "duplicate matcher binding");
                }
                let x = cx.bindings.len() as u32;
                cx.bindings.push(Binding { name, ctx, frag, chain: reps.clone() });
                prog.code.push(ins(M_FRAG, 0, x, frag, 0));
                i += 4;
                continue;
            }
            if t.kind[i + 1] == kind::OPEN_PAREN {
                let close = group_end(&cx.v(), i + 1, hi);
                if close >= hi {
                    return err(i + 1, "unbalanced repetition");
                }
                let (sep, op, next) = cx.kleene(close, hi)?;
                if reps.len() >= MAX_DEPTH {
                    return err(i, "repetitions nested too deeply");
                }
                let r = cx.rep_parent.len() as u8;
                cx.rep_parent.push(reps.last().copied().unwrap_or(0xFF));
                reps.push(r);
                repetition(cx, prog, i + 2, close, sep, op, r, reps)?;
                reps.pop();
                i = next;
                continue;
            }
        }
        if kind::is_open(k) {
            let close = group_end(&cx.v(), i, hi);
            if close >= hi {
                return err(i, "unbalanced delimiter in matcher");
            }
            let d = (k - kind::OPEN_PAREN) as u32 / 2;
            prog.code.push(ins(M_OPEN, 0, d, 0, 0));
            seq(cx, prog, i + 1, close, reps)?;
            prog.code.push(ins(M_CLOSE, 0, d, 0, 0));
            i = close + 1;
            continue;
        }
        i += emit_token(cx, prog, i);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn repetition(
    cx: &mut Cx,
    prog: &mut Program,
    lo: usize,
    hi: usize,
    sep: Option<usize>,
    op: u8,
    r: u8,
    reps: &mut Vec<u8>,
) -> R<()> {
    // `*` and `?` start with a split between the body and the exit; `+` enters the body directly.
    let split_at = pc(prog);
    if op != b'+' {
        prog.code.push(ins(M_SPLIT, 0, 0, 0, 0));
    }
    let body = pc(prog);
    prog.code.push(ins(M_ITER, 0, r as u32, 0, 0));
    seq(cx, prog, lo, hi, reps)?;
    match (op, sep) {
        (b'?', _) => {}
        (b'+', None) => {
            // Another iteration, or leave.
            let sp = pc(prog);
            prog.code.push(ins(M_SPLIT, 0, body, 0, 0));
            prog.code[sp as usize][2] = sp + 1;
        }
        (_, None) => prog.code.push(ins(M_JMP, 0, split_at, 0, 0)),
        (_, Some(s)) => {
            // After an iteration: leave, or consume the separator and run another iteration.
            let sp = pc(prog);
            prog.code.push(ins(M_SPLIT, 0, sp + 1, 0, 0));
            emit_token(cx, prog, s);
            prog.code.push(ins(M_JMP, 0, body, 0, 0));
            let exit = pc(prog);
            prog.code[sp as usize][2] = exit;
        }
    }
    let exit = pc(prog);
    if op != b'+' {
        prog.code[split_at as usize][1] = body;
        prog.code[split_at as usize][2] = exit;
    }
    Ok(())
}
