//! `&pin mut T` / `&pin const T` in fn signatures (pin_ergonomics; CPU post-pass over the collected tables): the header
//! kernels lower such a type as the plain reference (`OP_REF` reads only the mutability), so each parameter or return
//! type whose node is a chain of `TY_REF` / `TY_PAREN` holding a pinned reference gets its type rebuilt with `Pin<..>`
//! around that reference (`docs/TYPES.md` rule 641). The splice fails a build with a pinned reference anywhere else
//! in a header (`concorde-front` `header_pin`).

use crate::facts::Facts;
use concorde_resolve::consts::dk;
use concorde_syntax::ast as k;
use concorde_ty::consts::{NONE, tk};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// Whether the subtree of type node `n` holds a pinned reference.
fn has_pin(dump: &Dump<'_>, n: u32) -> bool {
    let end = n + dump.size(n).max(1);
    (n..end).any(|i| dump.kind(i) == k::TY_REF && dump.flags(i) & k::F_TY_PIN != 0)
}

/// Zero-allocation fast pre-check: whether `PARAMS` or the optional return type of fn node `fn_node` contains any
/// `TY_REF` with `F_TY_PIN`. Rejects >99.9% of functions in `pin_ergonomics` crates without allocating child `Vec`s.
fn has_pin_in_sig(head: &[u32], size: &[u32], fn_node: u32) -> bool {
    let end = fn_node as usize + size[fn_node as usize].max(1) as usize;
    let mut c = fn_node as usize + 1;
    while c < end && k::kind_of(head[c]) != k::PARAMS {
        c += size[c].max(1) as usize;
    }
    if c >= end {
        return false;
    }
    let p_end = (c + size[c].max(1) as usize).min(end);
    let sig_end = if p_end < end && (k::TY_PATH..=k::TY_TYPEOF).contains(&k::kind_of(head[p_end])) {
        (p_end + size[p_end].max(1) as usize).min(end)
    } else {
        p_end
    };
    head[c..sig_end]
        .iter()
        .any(|&h| k::kind_of(h) == k::TY_REF && k::flags_of(h) & k::F_TY_PIN != 0)
}

/// `t`, the plain lowering of type node `n`, with `Pin<..>` around its pinned references (`n` a chain of references
/// and parentheses; any other node is left as it is).
fn pinned(dump: &Dump<'_>, tcx: &mut Tcx, pin: u32, n: u32, t: u32, depth: u32) -> u32 {
    if depth > 64 {
        return t;
    }
    let inner = || dump.children(n).into_iter().find(|&c| dump.kind(c) != k::LIFETIME);
    match dump.kind(n) {
        k::TY_PAREN => match inner() {
            Some(c) => pinned(dump, tcx, pin, c, t, depth + 1),
            None => t,
        },
        k::TY_REF if matches!(tcx.kind(t), tk::REF | tk::REF_MUT) => {
            let Some(c) = inner() else { return t };
            let e = tcx.ent(t);
            let pointee = pinned(dump, tcx, pin, c, e[1], depth + 1);
            let r = if pointee == e[1] { t } else { tcx.mk(e[0], pointee, e[2]) };
            if dump.flags(n) & k::F_TY_PIN != 0 { tcx.adt(pin, &[r]) } else { r }
        }
        _ => t,
    }
}

pub(super) fn synth_pin_with(dump: &Dump<'_>, f: &Facts, w: &mut World, tcx: &mut Tcx, pin: u32) {
    let crates: Vec<u32> = (0..f.crate_features.len() as u32)
        .filter(|&c| f.crate_features[c as usize].iter().any(|x| x == "pin_ergonomics"))
        .collect();
    if crates.is_empty() || pin == NONE {
        return;
    }
    let (head, size) = (dump.c.parsed.ast.head.as_slice(), dump.c.parsed.ast.size.as_slice());
    for def in &dump.defs {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN)
            || def.node == NONE
            || !crates.contains(&def.krate)
            || !has_pin_in_sig(head, size, def.node)
        {
            continue;
        }
        let kids = dump.children(def.node);
        let Some(pi) = kids.iter().position(|&c| dump.kind(c) == k::PARAMS) else { continue };
        let params = kids[pi];
        // The parameters' types (the last type child of each `PARAM`), then the return type if the fn has one.
        let mut tys: Vec<Option<u32>> = dump
            .children(params)
            .into_iter()
            .filter(|&p| matches!(dump.kind(p), k::PARAM | k::SELF_PARAM))
            .map(|p| dump.children(p).into_iter().rev().find(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c))))
            .collect();
        let ret = kids.get(pi + 1).copied().filter(|&c| (k::TY_PATH..=k::TY_TYPEOF).contains(&dump.kind(c)));
        if !tys.iter().flatten().chain(ret.iter()).any(|&n| has_pin(dump, n)) {
            continue;
        }
        let sig = w.ty_of[def.id as usize];
        if sig == 0 || tcx.kind(sig) != tk::FN_PTR {
            continue;
        }
        let mut l = tcx.list(tcx.ent(sig)[1]).to_vec();
        if l.len() != tys.len() + 2 {
            continue;
        }
        tys.push(if dump.flags(def.node) & k::F_HAS_RET != 0 { ret } else { None });
        for (i, n) in tys.into_iter().enumerate() {
            if let Some(n) = n.filter(|&n| has_pin(dump, n)) {
                l[i + 1] = pinned(dump, tcx, pin, n, l[i + 1], 0);
            }
        }
        let nl = tcx.intern_list(&l);
        w.ty_of[def.id as usize] = tcx.mk(tk::FN_PTR, nl, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::has_pin_in_sig;
    use concorde_syntax::ast as k;

    fn node_h(kind: u16, flags: u32) -> u32 {
        (flags << 16) | kind as u32
    }

    #[test]
    fn wave124_has_pin_in_sig_detects_param_and_ret_pins_without_body_false_positives() {
        // fn f(x: &u8) -> &u8 { let _: &pin mut u8; } -> false (pin only in body)
        let head = [
            node_h(k::FN, k::F_HAS_RET),
            node_h(k::PARAMS, 0),
            node_h(k::PARAM, 0),
            node_h(k::TY_REF, 0),
            node_h(k::TY_REF, 0),
            node_h(k::FN_BODY, 0),
            node_h(k::TY_REF, k::F_TY_PIN),
        ];
        let size = [7, 3, 2, 1, 1, 2, 1];
        assert!(!has_pin_in_sig(&head, &size, 0));

        // Pin in param type -> true
        let mut head_p = head;
        head_p[3] = node_h(k::TY_REF, k::F_TY_PIN);
        assert!(has_pin_in_sig(&head_p, &size, 0));

        // Pin in return type -> true
        let mut head_r = head;
        head_r[4] = node_h(k::TY_REF, k::F_TY_PIN);
        assert!(has_pin_in_sig(&head_r, &size, 0));
    }
}
