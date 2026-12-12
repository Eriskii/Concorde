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
    let signed = match t.as_bytes().first() {
        Some(b'i') => true,
        Some(b'u') => false,
        _ => return None,
    };
    let i = match &t[1..] {
        "8" => 0,
        "16" => 1,
        "32" => 2,
        "64" => 3,
        "128" => 4,
        "size" => 5,
        _ => return None,
    };
    Some((signed, i))
}

/// The discriminant type an enum's `repr` gives it (rustc's `ReprOptions::discr_type`): the last integer type its
/// `repr(..)` lists name, as a type id, or `None` (then it is `isize`).
pub fn repr_discr_ty(d: &Dump, n: u32) -> Option<u32> {
    use crate::consts::ty;
    let mut found = None;
    for list in repr_lists(d, n, |_, _| {}) {
        for t in &list {
            if let Some((signed, i)) = repr_int_name(t) {
                found = Some(if signed { ty::INT0 + i } else { ty::UINT0 + i });
            }
        }
    }
    found
}
