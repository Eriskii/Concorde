//! Milestone 46 iterator extensions:
//! - Two-iterator comparison consumers: `Iterator::{eq, ne, lt, le, gt, ge, cmp}`
//! - Slice splitting/grouping drivers: `slice::{chunk_by, splitn, rsplitn}`
//! - `Vec::splice(range, replace)` iterator driver (`for x in v.splice(...)` & `.splice(...).collect()`)

use std::collections::HashMap;

use super::consumers::lower_iter_consumer_chain;
use super::lower::{PreparedDriver, PreparedLoopKind, emit_bind_as_slice};
use super::lower_helpers::{emit_closure_eval_block, emit_iter_pat_bind};
use super::parse::{parse_iter_closure, parse_simple_iter_src, split_range_expr, try_parse_iter_chain};
use super::walk::desugar_iter_block;
use super::{IterBaseKind, IterConsumer, IterVal, SimpleIterSrc};
use crate::modules::pretok::{PreTok, lex_pre_tokens, split_iter_call_args};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IterCmpKind {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Cmp,
}

impl IterCmpKind {
    pub(crate) fn from_method(name: &str) -> Option<Self> {
        match name {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "lt" => Some(Self::Lt),
            "le" => Some(Self::Le),
            "gt" => Some(Self::Gt),
            "ge" => Some(Self::Ge),
            "cmp" => Some(Self::Cmp),
            _ => None,
        }
    }
}

pub(super) fn consumer_known_ret_ty(consumer: Option<&IterConsumer>) -> Option<&'static str> {
    match consumer? {
        IterConsumer::IterCmp(IterCmpKind::Cmp, _) => Some("Ordering"),
        IterConsumer::IterCmp(_, _) | IterConsumer::Any(_) | IterConsumer::All(_) => Some("bool"),
        IterConsumer::Count => Some("usize"),
        _ => None,
    }
}

/// Materialize a consumerless iterator expression (e.g. `b.iter().map(...)`, `s.chars()`) into a
/// collected `Vec` token stream when `toks` is a valid consumerless iterator chain.
fn try_materialize_iter_expr(
    toks: &[PreTok],
    col_kinds: &HashMap<String, &'static str>,
    uid: &mut usize,
) -> Option<Vec<PreTok>> {
    let mut with_collect = toks.to_vec();
    with_collect.extend(lex_pre_tokens(".collect()").unwrap());
    let chain = try_parse_iter_chain(&with_collect, 0, true, col_kinds)?;
    if chain.end != with_collect.len() {
        return None;
    }
    Some(lower_iter_consumer_chain(&chain, None, uid, col_kinds))
}

/// Prepare Milestone 46 drivers (`SliceChunkBy`, `SliceSplitN`, `SliceRSplitN`, `VecSplice`).
pub(super) fn try_prepare_m46_driver(
    src: &SimpleIterSrc,
    init_var: String,
    outer_lbl: Option<String>,
    col_kinds: &HashMap<String, &'static str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> Option<PreparedDriver> {
    match src.kind {
        IterBaseKind::SliceChunkBy => {
            let cl = parse_iter_closure(src.extra_arg.as_deref()?)?;
            if cl.params.len() != 2 {
                return None;
            }
            let id = *uid;
            *uid += 1;
            let (sv, lv, pv, stv, av, bv, okv) = (
                format!("__it_cbs_{}", id),
                format!("__it_cbl_{}", id),
                format!("__it_cbp_{}", id),
                format!("__it_cbb_{}", id),
                format!("__it_cba_{}", id),
                format!("__it_cby_{}", id),
                format!("__it_cbo_{}", id),
            );
            emit_bind_as_slice(&src.recv_toks, &sv, id, pre);
            pre.extend(
                lex_pre_tokens(&format!("let {}: usize = {}.len(); let mut {}: usize = 0usize;", lv, sv, pv)).unwrap(),
            );
            let mut body_head = lex_pre_tokens(&format!(
                "let {}: usize = {}; {} += 1usize; while {} < {} {{ let {} = &{}[{} - 1usize]; let {} = &{}[{}]; let {}: bool = {{",
                stv, pv, pv, pv, lv, av, sv, pv, bv, sv, pv, okv
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &av, None, false, &mut body_head);
            emit_iter_pat_bind(&cl.params[1], &bv, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; if !{} {{ break; }} {} += 1usize; }} let {} = &{}[{}..{}];",
                    okv, pv, init_var, sv, stv, pv
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("{} < {}", pv, lv)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::SliceSplitN => {
            let args = split_iter_call_args(src.extra_arg.as_deref()?);
            if args.len() != 2 {
                return None;
            }
            let cl = parse_iter_closure(&args[1])?;
            if cl.params.len() != 1 {
                return None;
            }
            let id = *uid;
            *uid += 1;
            let (sv, lv, pv, leftv, dv, stv, fv, ev, okv, slv) = (
                format!("__it_sns_{}", id),
                format!("__it_snl_{}", id),
                format!("__it_snp_{}", id),
                format!("__it_snn_{}", id),
                format!("__it_snd_{}", id),
                format!("__it_snb_{}", id),
                format!("__it_snf_{}", id),
                format!("__it_sne_{}", id),
                format!("__it_sno_{}", id),
                format!("__it_snw_{}", id),
            );
            emit_bind_as_slice(&src.recv_toks, &sv, id, pre);
            pre.extend(
                lex_pre_tokens(&format!(
                    "let {}: usize = {}.len(); let mut {}: usize = 0usize; let mut {}: usize = (",
                    lv, sv, pv, leftv
                ))
                .unwrap(),
            );
            pre.extend(args[0].iter().cloned());
            pre.extend(lex_pre_tokens(&format!(") as usize; let mut {}: bool = {} == 0usize;", dv, leftv)).unwrap());
            let mut body_head = lex_pre_tokens(&format!(
                "let {} = if {} == 1usize {{ {} = true; &{}[{}..{}] }} else {{ \
                 let {}: usize = {}; let mut {}: bool = false; while {} < {} {{ \
                 let {} = &{}[{}]; let {}: bool = {{",
                init_var, leftv, dv, sv, pv, lv, stv, pv, fv, pv, lv, ev, sv, pv, okv
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &ev, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = true; break; }} {} += 1usize; }} \
                     if {} {{ let {} = &{}[{}..{}]; {} += 1usize; {} -= 1usize; {} }} \
                     else {{ {} = true; &{}[{}..{}] }} }};",
                    okv, fv, pv, fv, slv, sv, stv, pv, pv, leftv, slv, dv, sv, stv, lv
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", dv)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::SliceRSplitN => {
            let args = split_iter_call_args(src.extra_arg.as_deref()?);
            if args.len() != 2 {
                return None;
            }
            let cl = parse_iter_closure(&args[1])?;
            if cl.params.len() != 1 {
                return None;
            }
            let id = *uid;
            *uid += 1;
            let (sv, ev, leftv, dv, hiv, fv, elv, okv) = (
                format!("__it_rns_{}", id),
                format!("__it_rne_{}", id),
                format!("__it_rnn_{}", id),
                format!("__it_rnd_{}", id),
                format!("__it_rnh_{}", id),
                format!("__it_rnf_{}", id),
                format!("__it_rnx_{}", id),
                format!("__it_rno_{}", id),
            );
            emit_bind_as_slice(&src.recv_toks, &sv, id, pre);
            pre.extend(
                lex_pre_tokens(&format!("let mut {}: usize = {}.len(); let mut {}: usize = (", ev, sv, leftv)).unwrap(),
            );
            pre.extend(args[0].iter().cloned());
            pre.extend(lex_pre_tokens(&format!(") as usize; let mut {}: bool = {} == 0usize;", dv, leftv)).unwrap());
            let mut body_head = lex_pre_tokens(&format!(
                "let {} = if {} == 1usize {{ {} = true; &{}[0usize..{}] }} else {{ \
                 let {}: usize = {}; let mut {}: bool = false; while {} > 0usize {{ \
                 {} -= 1usize; let {} = &{}[{}]; let {}: bool = {{",
                init_var, leftv, dv, sv, ev, hiv, ev, fv, ev, ev, elv, sv, ev, okv
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &elv, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = true; break; }} }} \
                     if {} {{ {} -= 1usize; &{}[{} + 1usize..{}] }} \
                     else {{ {} = true; &{}[0usize..{}] }} }};",
                    okv, fv, fv, leftv, sv, ev, hiv, dv, sv, hiv
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", dv)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::VecSplice => {
            let args = split_iter_call_args(src.extra_arg.as_deref()?);
            if args.len() != 2 {
                return None;
            }
            let id = *uid;
            *uid += 1;
            let sp_var = format!("__it_sp_{}", id);
            let idx_var = format!("__it_spi_{}", id);
            // If the replacement argument is itself a consumerless iterator chain (not a bare range),
            // materialize it into a temporary Vec before invoking `__eris_vec_splice`.
            let rep_toks = if split_range_expr(&args[1]).is_none() {
                try_materialize_iter_expr(&args[1], col_kinds, uid)
                    .unwrap_or_else(|| desugar_iter_block(&args[1], uid, col_kinds))
            } else {
                args[1].clone()
            };
            pre.extend(lex_pre_tokens(&format!("let {} = __eris_vec_splice(", sp_var)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.push(PreTok::punct(","));
            pre.extend(args[0].iter().cloned());
            pre.push(PreTok::punct(","));
            pre.extend(rep_toks);
            pre.extend(lex_pre_tokens(");").unwrap());
            let mut src_toks = lex_pre_tokens(&format!("(0usize..{}.len())", sp_var)).unwrap();
            if src.is_rev {
                src_toks.extend(lex_pre_tokens(".rev()").unwrap());
            }
            let body_head = lex_pre_tokens(&format!("let {} = {}.get({} as i64);", init_var, sp_var, idx_var)).unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: src_toks,
                    body_head,
                    outer_lbl,
                },
            })
        }
        _ => None,
    }
}

enum RhsSource {
    Slice { var: String, idx_var: String, is_rev: bool },
    Range { cur_var: String, end_var: String, incl: bool },
}

/// Lower `Iterator::{eq, ne, lt, le, gt, ge, cmp}` consumers (lazy short-circuit on LHS!).
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_iter_cmp_consumer(
    kind: IterCmpKind,
    rhs_toks: &[PreTok],
    cur_val: &IterVal,
    brk: &str,
    col_kinds: &HashMap<String, &'static str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
    loop_body: &mut Vec<PreTok>,
    post: &mut Vec<PreTok>,
) {
    let id = *uid;
    *uid += 1;
    let lhs_is_ref = cur_val.is_ref();

    // Classify RHS: (1) range `a..b`/`a..=b`, (2) simple `.iter()`/`.rev()`/`.copied()`,
    // (3) arbitrary consumerless iterator chain, or (4) direct slice/array/Vec expression.
    let rhs_src = if let Some((st, en, incl)) = split_range_expr(rhs_toks) {
        let cv = format!("__ic_rc_{}", id);
        let ev = format!("__ic_re_{}", id);
        pre.extend(lex_pre_tokens(&format!("let mut {} = (", cv)).unwrap());
        pre.extend(st);
        pre.extend(lex_pre_tokens(&format!("); let {} = (", ev)).unwrap());
        pre.extend(en);
        pre.extend(lex_pre_tokens(");").unwrap());
        RhsSource::Range { cur_var: cv, end_var: ev, incl }
    } else if let Some(ss) = parse_simple_iter_src(rhs_toks, col_kinds)
        && matches!(ss.kind, IterBaseKind::Iter | IterBaseKind::IterMut)
    {
        let sv = format!("__ic_rs_{}", id);
        let iv = format!("__ic_ri_{}", id);
        emit_bind_as_slice(&ss.recv_toks, &sv, id, pre);
        pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0usize;", iv)).unwrap());
        RhsSource::Slice { var: sv, idx_var: iv, is_rev: ss.is_rev }
    } else if let Some(mat) = try_materialize_iter_expr(rhs_toks, col_kinds, uid) {
        let sv = format!("__ic_rs_{}", id);
        let iv = format!("__ic_ri_{}", id);
        pre.extend(lex_pre_tokens(&format!("let {} = ", sv)).unwrap());
        pre.extend(mat);
        pre.extend(lex_pre_tokens(&format!("; let mut {}: usize = 0usize;", iv)).unwrap());
        RhsSource::Slice { var: sv, idx_var: iv, is_rev: false }
    } else {
        let sv = format!("__ic_rs_{}", id);
        let iv = format!("__ic_ri_{}", id);
        let rhs_d = desugar_iter_block(rhs_toks, uid, col_kinds);
        pre.extend(lex_pre_tokens(&format!("let {} = ", sv)).unwrap());
        pre.extend(rhs_d);
        pre.extend(lex_pre_tokens(&format!("; let mut {}: usize = 0usize;", iv)).unwrap());
        RhsSource::Slice { var: sv, idx_var: iv, is_rev: false }
    };

    let (has_rhs_expr, rhs_elem_expr, rhs_elem_is_ref, adv_stmt) = match &rhs_src {
        RhsSource::Slice { var, idx_var, is_rev } => {
            let has = format!("{} < {}.len()", idx_var, var);
            let pos = if *is_rev { format!("{}.len() - 1usize - {}", var, idx_var) } else { idx_var.clone() };
            let el = if lhs_is_ref { format!("&{}[{}]", var, pos) } else { format!("{}[{}]", var, pos) };
            let adv = format!("{} += 1usize;", idx_var);
            (has, el, lhs_is_ref, adv)
        }
        RhsSource::Range { cur_var, end_var, incl } => {
            let has = if *incl { format!("{} <= {}", cur_var, end_var) } else { format!("{} < {}", cur_var, end_var) };
            let el = if lhs_is_ref { format!("&{}", cur_var) } else { cur_var.clone() };
            let adv = format!("{} += 1;", cur_var);
            (has, el, lhs_is_ref, adv)
        }
    };

    let lv = format!("__ic_lv_{}", id);
    if matches!(kind, IterCmpKind::Eq | IterCmpKind::Ne) {
        let okv = format!("__ic_ok_{}", id);
        pre.extend(lex_pre_tokens(&format!("let mut {}: bool = true;", okv)).unwrap());
        loop_body.extend(
            lex_pre_tokens(&format!("if !({}) {{ {} = false; {} }} let {} = ", has_rhs_expr, okv, brk, lv)).unwrap(),
        );
        loop_body.extend(cur_val.materialize_expr());
        loop_body.extend(
            lex_pre_tokens(&format!("; if !({} == {}) {{ {} = false; {} }} {}", lv, rhs_elem_expr, okv, brk, adv_stmt))
                .unwrap(),
        );
        post.extend(
            lex_pre_tokens(&format!(
                "if {} && ({}) {{ {} = false; }} {}",
                okv,
                has_rhs_expr,
                okv,
                if kind == IterCmpKind::Eq { okv.clone() } else { format!("!{}", okv) }
            ))
            .unwrap(),
        );
    } else {
        let ov = format!("__ic_ord_{}", id);
        let dv = format!("__ic_dn_{}", id);
        let eov = format!("__ic_eo_{}", id);
        pre.extend(
            lex_pre_tokens(&format!("let mut {}: Ordering = Ordering::Equal; let mut {}: bool = false;", ov, dv))
                .unwrap(),
        );
        loop_body.extend(
            lex_pre_tokens(&format!(
                "if !({}) {{ {} = Ordering::Greater; {} = true; {} }} let {} = ",
                has_rhs_expr, ov, dv, brk, lv
            ))
            .unwrap(),
        );
        loop_body.extend(cur_val.materialize_expr());
        let cmp_rhs = if rhs_elem_is_ref { rhs_elem_expr } else { format!("&({})", rhs_elem_expr) };
        loop_body.extend(
            lex_pre_tokens(&format!(
                "; let {}: Ordering = ({}).cmp({}); if {} != Ordering::Equal {{ {} = {}; {} = true; {} }} {}",
                eov, lv, cmp_rhs, eov, ov, eov, dv, brk, adv_stmt
            ))
            .unwrap(),
        );
        let final_expr = match kind {
            IterCmpKind::Cmp => ov.clone(),
            IterCmpKind::Lt => format!("{} == Ordering::Less", ov),
            IterCmpKind::Le => format!("{} != Ordering::Greater", ov),
            IterCmpKind::Gt => format!("{} == Ordering::Greater", ov),
            IterCmpKind::Ge => format!("{} != Ordering::Less", ov),
            _ => unreachable!(),
        };
        post.extend(
            lex_pre_tokens(&format!("if !{} && ({}) {{ {} = Ordering::Less; }} {}", dv, has_rhs_expr, ov, final_expr))
                .unwrap(),
        );
    }
}
