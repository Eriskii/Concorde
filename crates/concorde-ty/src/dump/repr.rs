//! The `repr(..)` attributes of an item, read from the header arena's tokens: shared by the solver (an enum's
//! discriminant type, `World::discr_ty`) and the layout's ADT table (`concorde_layout::header_adt`).

use super::Dump;
use concorde_resolve::harness::cfg::{CfgSet, eval_pred};
use concorde_syntax::ast;

/// The tokens inside `( .. )` starting at `toks[open]` (which is `(`), without the outer parentheses.
fn inner_list(toks: &[String], open: usize) -> Vec<String> {
    let mut depth = 0;
    let mut inner = Vec::new();
    for (j, t) in toks.iter().enumerate().skip(open) {
        match t.as_str() {
            "(" => depth += 1,
            ")" => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        if depth > 0 && j > open {
            inner.push(t.clone());
        }
    }
    inner
}

/// The `repr(..)` lists that apply to the item at node `n`, each as the tokens between its parentheses:
/// `#[repr(..)]` attributes, and `#[cfg_attr(PRED, repr(..), ..)]` whose predicate holds on aarch64-apple-darwin
/// (the header arena is not expanded, so `cfg_attr` is still there). `other` sees every other attribute's name and
/// tokens (`rustc_scalable_vector` for the layout).
pub fn repr_lists(d: &Dump, n: u32, mut other: impl FnMut(&str, &[String])) -> Vec<Vec<String>> {
    let p = &d.c.parsed;
    let mut out = Vec::new();
    let mut cfg: Option<CfgSet> = None;
    for a in d.children(n) {
        if d.kind(a) != ast::ATTR {
            continue;
        }
        let name = d.sym(d.payload(a));
        let (t0, t1) = (p.ast.tok_lo.as_slice()[a as usize] as usize, p.ast.tok_hi.as_slice()[a as usize] as usize);
        let toks: Vec<String> = (t0..t1).map(|t| p.tok_text(t)).collect();
        match name.as_str() {
            "repr" => {
                if let Some(open) = toks.iter().position(|t| t == "repr").map(|i| i + 1)
                    && toks.get(open).is_some_and(|t| t == "(")
                {
                    out.push(inner_list(&toks, open));
                }
            }
            "cfg_attr" => {
                // `# [ cfg_attr ( PRED , attr , .. ) ]`: find `(` after cfg_attr, evaluate PRED, then the `repr(..)` lists.
                let Some(open) = toks.iter().position(|t| t == "cfg_attr").map(|i| i + 1) else { continue };
                let cfg = cfg.get_or_insert_with(|| CfgSet::darwin_aarch64(&[]));
                let (holds, after) = eval_pred(p, t0 + open + 1, cfg);
                if !holds {
                    continue;
                }
                let rest = &toks[after - t0..];
                for i in 0..rest.len() {
                    if rest[i] == "repr" && rest.get(i + 1).is_some_and(|t| t == "(") {
                        out.push(inner_list(rest, i + 1));
                    }
                }
            }
            s => other(s, &toks),
        }
    }
    out
}

/// The integer type a `repr(..)` list names (`u8`, `i32`, `isize`, ..): `(signed, index)` with the index in
/// `consts::ty::INT0` / `UINT0` order (8, 16, 32, 64, 128 bits, then the pointer-sized type).
pub fn repr_int_name(t: &str) -> Option<(bool, u32)> {
    repr_int_name_bytes(t.as_bytes())
}

#[inline]
fn repr_int_name_bytes(b: &[u8]) -> Option<(bool, u32)> {
    let signed = match b.first()? {
        b'i' => true,
        b'u' => false,
        _ => return None,
    };
    let i = match &b[1..] {
        b"8" => 0,
        b"16" => 1,
        b"32" => 2,
        b"64" => 3,
        b"128" => 4,
        b"size" => 5,
        _ => return None,
    };
    Some((signed, i))
}

#[inline]
fn scan_repr_parens(tlo: &[u32], thi: &[u32], src: &[u8], open: usize, t1: usize, found: &mut Option<u32>) {
    use crate::consts::ty;
    let mut depth = 0i32;
    for j in open..t1 {
        let tok = &src[tlo[j] as usize..thi[j] as usize];
        match tok {
            b"(" => depth += 1,
            b")" => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ if depth > 0 && j > open => {
                if let Some((signed, i)) = repr_int_name_bytes(tok) {
                    *found = Some(if signed { ty::INT0 + i } else { ty::UINT0 + i });
                }
            }
            _ => {}
        }
    }
}

/// Zero-allocation slice view for scanning an enum's `#[repr(..)]` attributes without touching `Dump` (so
/// `World::build` can run it on a scoped thread). Returns `Err(())` only if the item carries a `#[cfg_attr(..)]`
/// attribute that requires full `eval_pred` via [`repr_discr_ty`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn repr_discr_ty_fast(
    head: &[u32],
    size: &[u32],
    payload: &[u32],
    tok_lo: &[u32],
    tok_hi: &[u32],
    tlo: &[u32],
    thi: &[u32],
    src: &[u8],
    n_lex: usize,
    sym_lo: &[u32],
    sym_hi: &[u32],
    crate_syms: &[String],
    n: u32,
) -> Result<Option<u32>, ()> {
    let mut found = None;
    let end = n + size[n as usize];
    let mut a = n + 1;
    while a < end {
        if ast::kind_of(head[a as usize]) == ast::ATTR {
            let sid = payload[a as usize] as usize;
            let name: &[u8] = if sid < n_lex {
                let lo = sym_lo[sid];
                if lo == u32::MAX {
                    concorde_lex::sym::PRESEEDED.get(sid).map_or(&[], |s| s.as_bytes())
                } else {
                    &src[lo as usize..sym_hi[sid] as usize]
                }
            } else {
                crate_syms.get(sid - n_lex).map_or(&[], String::as_bytes)
            };
            if name == b"cfg_attr" {
                return Err(());
            }
            if name == b"repr" {
                let (t0, t1) = (tok_lo[a as usize] as usize, tok_hi[a as usize] as usize);
                for j in t0..t1 {
                    if &src[tlo[j] as usize..thi[j] as usize] == b"repr" {
                        let open = j + 1;
                        if open < t1 && &src[tlo[open] as usize..thi[open] as usize] == b"(" {
                            scan_repr_parens(tlo, thi, src, open, t1, &mut found);
                        }
                        break;
                    }
                }
            }
        }
        a += size[a as usize].max(1);
    }
    Ok(found)
}

/// The discriminant type an enum's `repr` gives it (rustc's `ReprOptions::discr_type`): the last integer type its
/// `repr(..)` lists name, as a type id, or `None` (then it is `isize`).
pub fn repr_discr_ty(d: &Dump, n: u32) -> Option<u32> {
    let p = &d.c.parsed;
    let (head, size, payload) = (p.ast.head.as_slice(), p.ast.size.as_slice(), p.ast.payload.as_slice());
    let (tok_lo, tok_hi) = (p.ast.tok_lo.as_slice(), p.ast.tok_hi.as_slice());
    let (tlo, thi, src) = (p.lex.lo.as_slice(), p.lex.hi.as_slice(), p.src());
    if let Ok(fast) = repr_discr_ty_fast(
        head,
        size,
        payload,
        tok_lo,
        tok_hi,
        tlo,
        thi,
        src,
        d.c.n_lex_symbols,
        p.lex.sym_lo.as_slice(),
        p.lex.sym_hi.as_slice(),
        &d.c.crate_sym_names,
        n,
    ) {
        return fast;
    }
    let mut found = None;
    let mut cfg: Option<CfgSet> = None;
    let sym = d.c.sym_bytes_fn();
    let end = n + size[n as usize];
    let mut a = n + 1;
    while a < end {
        if ast::kind_of(head[a as usize]) == ast::ATTR {
            let name = sym(payload[a as usize]);
            if *name == *b"repr" {
                let (t0, t1) = (tok_lo[a as usize] as usize, tok_hi[a as usize] as usize);
                for j in t0..t1 {
                    if &src[tlo[j] as usize..thi[j] as usize] == b"repr" {
                        let open = j + 1;
                        if open < t1 && &src[tlo[open] as usize..thi[open] as usize] == b"(" {
                            scan_repr_parens(tlo, thi, src, open, t1, &mut found);
                        }
                        break;
                    }
                }
            } else if *name == *b"cfg_attr" {
                let (t0, t1) = (tok_lo[a as usize] as usize, tok_hi[a as usize] as usize);
                if let Some(open) = (t0..t1)
                    .find(|&j| &src[tlo[j] as usize..thi[j] as usize] == b"cfg_attr")
                    .map(|j| j + 1)
                {
                    let cfg = cfg.get_or_insert_with(|| CfgSet::darwin_aarch64(&[]));
                    let (holds, after) = eval_pred(p, open + 1, cfg);
                    if holds {
                        for j in after..t1 {
                            if &src[tlo[j] as usize..thi[j] as usize] == b"repr"
                                && j + 1 < t1
                                && &src[tlo[j + 1] as usize..thi[j + 1] as usize] == b"("
                            {
                                scan_repr_parens(tlo, thi, src, j + 1, t1, &mut found);
                            }
                        }
                    }
                }
            }
        }
        a += size[a as usize].max(1);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consts::ty;

    fn lex_simple(src: &str) -> (Vec<u32>, Vec<u32>) {
        let mut tlo = Vec::new();
        let mut thi = Vec::new();
        let b = src.as_bytes();
        let mut i = 0;
        while i < b.len() {
            if b[i].is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b[i].is_ascii_alphanumeric() || b[i] == b'_' {
                let lo = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                tlo.push(lo as u32);
                thi.push(i as u32);
            } else {
                tlo.push(i as u32);
                thi.push((i + 1) as u32);
                i += 1;
            }
        }
        (tlo, thi)
    }

    #[test]
    fn repr_discr_ty_fast_matches_repr_int_rules_and_detects_cfg_attr() {
        // Node 0: ENUM with 3 ATTR children: #[doc], #[repr(C, align(8), u8)], #[repr(i32)].
        let src = "#[doc] #[repr(C, align(8), u8)] #[repr(i32)] #[cfg_attr(unix, repr(u16))]";
        let (tlo, thi) = lex_simple(src);
        let tok_of = |needle: &str, start: usize| -> usize {
            (start..tlo.len()).find(|&t| &src[tlo[t] as usize..thi[t] as usize] == needle).unwrap()
        };
        let doc_lo = tok_of("#", 0);
        let r1_lo = tok_of("#", doc_lo + 1);
        let r2_lo = tok_of("#", r1_lo + 1);
        let cfg_lo = tok_of("#", r2_lo + 1);
        let crate_syms = vec!["doc".to_string(), "repr".to_string(), "cfg_attr".to_string()];

        let head = [
            ast::ENUM as u32,
            ast::ATTR as u32,
            ast::ATTR as u32,
            ast::ATTR as u32,
        ];
        let size = [4, 1, 1, 1];
        let payload = [0, 0, 1, 1];
        let tok_lo = [0, doc_lo as u32, r1_lo as u32, r2_lo as u32];
        let tok_hi = [0, r1_lo as u32, r2_lo as u32, cfg_lo as u32];
        // Last repr int wins (`i32` after `u8`).
        let got = repr_discr_ty_fast(
            &head,
            &size,
            &payload,
            &tok_lo,
            &tok_hi,
            &tlo,
            &thi,
            src.as_bytes(),
            0,
            &[],
            &[],
            &crate_syms,
            0,
        );
        assert_eq!(got, Ok(Some(ty::INT0 + 2)));

        // Adding a `cfg_attr` child signals `Err(())` so `World::build` falls back to `eval_pred`.
        let head_cfg = [ast::ENUM as u32, ast::ATTR as u32, ast::ATTR as u32];
        let size_cfg = [3, 1, 1];
        let payload_cfg = [0, 1, 2];
        let tok_lo_cfg = [0, r1_lo as u32, cfg_lo as u32];
        let tok_hi_cfg = [0, r2_lo as u32, tlo.len() as u32];
        let got_cfg = repr_discr_ty_fast(
            &head_cfg,
            &size_cfg,
            &payload_cfg,
            &tok_lo_cfg,
            &tok_hi_cfg,
            &tlo,
            &thi,
            src.as_bytes(),
            0,
            &[],
            &[],
            &crate_syms,
            0,
        );
        assert_eq!(got_cfg, Err(()));
    }
}
