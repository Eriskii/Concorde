//! Driver loop synthesis and consumer lowering (`collect`, `sum`, `fold`, `find`, `any`, `all`, `for_each`, etc.).

use std::collections::HashMap;

use super::lower_helpers::{
    chain_needs_nested_break_label, emit_closure_eval_block, emit_iter_adapters, emit_iter_val_bind,
    extract_option_inner_ty, extract_pair_vec_tys, extract_vec_inner_ty, is_known_scalar_ty, prepare_zip_side,
    split_paren_tuple, ty_default_zero_str,
};
use super::walk::desugar_iter_block;
use super::{IterBaseKind, IterConsumer, IterDriver, IterVal, ParsedIterChain, SimpleIterSrc};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, split_top_level_commas};

pub(crate) struct PreparedDriver {
    pub(super) init_val: IterVal,
    pub(super) break_lbl: Option<String>,
    pub(super) loop_kind: PreparedLoopKind,
}

pub(crate) enum PreparedLoopKind {
    SingleFor { init_var: String, source_toks: Vec<PreTok>, body_head: Vec<PreTok>, outer_lbl: Option<String> },
    ChainFor { init_var: String, sources: Vec<(Vec<PreTok>, Vec<PreTok>)>, lbl: String },
    ZipRangeFor { idx_var: String, min_len_var: String, body_head: Vec<PreTok>, outer_lbl: Option<String> },
    ZipCharWhile { cond: Vec<PreTok>, body_head: Vec<PreTok>, outer_lbl: Option<String> },
}

pub(crate) fn prepare_btree_loop_src(
    src: &SimpleIterSrc,
    idx_var: &str,
    uid: &mut usize,
) -> (Vec<PreTok>, Vec<PreTok>, IterVal) {
    let mut range_toks = vec![PreTok::synth(PreTokKind::LParen, "(")];
    range_toks.extend(lex_pre_tokens("0usize..").unwrap());
    range_toks.extend(src.recv_toks.iter().cloned());
    range_toks.extend(lex_pre_tokens(".len())").unwrap());
    if src.is_rev {
        range_toks.extend(lex_pre_tokens(".rev()").unwrap());
    }
    let id = *uid;
    *uid += 1;
    let mut head = Vec::new();
    match src.kind {
        IterBaseKind::BTreeMapIter => {
            let kv = format!("__it_bkv_{}", id);
            let kr = format!("__it_bk_{}", id);
            let vr = format!("__it_bv_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_key_opt_at({}).unwrap(); let {} = &{}; let {} = ",
                    idx_var, kr, kv, vr
                ))
                .unwrap(),
            );
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
            let val = IterVal::Pair(Box::new(IterVal::Var(kr, true)), Box::new(IterVal::Var(vr, true)));
            (range_toks, head, val)
        }
        IterBaseKind::BTreeMapKeys => {
            let kv = format!("__it_bkv_{}", id);
            let kr = format!("__it_bk_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(
                lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap(); let {} = &{};", idx_var, kr, kv)).unwrap(),
            );
            (range_toks, head, IterVal::Var(kr, true))
        }
        IterBaseKind::BTreeMapValues => {
            let vr = format!("__it_bv_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", vr)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
            (range_toks, head, IterVal::Var(vr, true))
        }
        IterBaseKind::BTreeSetIter => {
            let sr = format!("__it_bs_{}", id);
            head.extend(lex_pre_tokens(&format!("let {} = ", sr)).unwrap());
            head.extend(src.recv_toks.iter().cloned());
            head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_var)).unwrap());
            (range_toks, head, IterVal::Var(sr, true))
        }
        _ => unreachable!(),
    }
}

pub(crate) fn prepare_driver(
    driver: &IterDriver,
    user_label: Option<&str>,
    needs_nested_lbl: bool,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> PreparedDriver {
    let make_outer_lbl = |uid: &mut usize| -> Option<String> {
        if !needs_nested_lbl {
            return None;
        }
        match user_label {
            Some(l) => Some(l.to_string()),
            None => {
                let l = format!("'__it_fm_{}", *uid);
                *uid += 1;
                Some(l)
            }
        }
    };

    match driver {
        IterDriver::Single(src) => {
            let init_var = format!("__it_{}", *uid);
            *uid += 1;
            let outer_lbl = make_outer_lbl(uid);
            if src.kind.is_btree_kind() {
                let (source_toks, body_head, init_val) = prepare_btree_loop_src(src, &init_var, uid);
                PreparedDriver {
                    init_val,
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::SingleFor { init_var, source_toks, body_head, outer_lbl },
                }
            } else if src.kind == IterBaseKind::CharIndices {
                let id = *uid;
                *uid += 1;
                let s_var = format!("__it_cis_{}", id);
                let off_var = format!("__it_cio_{}", id);
                let idx_var = format!("__it_cii_{}", id);
                pre.extend(lex_pre_tokens(&format!("let {}: &str = (", s_var)).unwrap());
                pre.extend(src.recv_toks.iter().cloned());
                if src.is_rev {
                    pre.extend(
                        lex_pre_tokens(&format!(").as_str(); let mut {}: usize = {}.len();", off_var, s_var)).unwrap(),
                    );
                } else {
                    pre.extend(lex_pre_tokens(&format!(").as_str(); let mut {}: usize = 0usize;", off_var)).unwrap());
                }
                let source_toks = if src.is_rev {
                    lex_pre_tokens(&format!("{}.chars().rev()", s_var)).unwrap()
                } else {
                    lex_pre_tokens(&format!("{}.chars()", s_var)).unwrap()
                };
                let body_head = if src.is_rev {
                    lex_pre_tokens(&format!(
                        "{} -= {}.len_utf8(); let {}: usize = {};",
                        off_var, init_var, idx_var, off_var
                    ))
                    .unwrap()
                } else {
                    lex_pre_tokens(&format!(
                        "let {}: usize = {}; {} += {}.len_utf8();",
                        idx_var, off_var, off_var, init_var
                    ))
                    .unwrap()
                };
                PreparedDriver {
                    init_val: IterVal::Pair(
                        Box::new(IterVal::Var(idx_var, false)),
                        Box::new(IterVal::Var(init_var.clone(), false)),
                    ),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::SingleFor { init_var, source_toks, body_head, outer_lbl },
                }
            } else if src.kind == IterBaseKind::RSplit {
                let id = *uid;
                *uid += 1;
                let rem_var = format!("__it_rsr_{}", id);
                let done_var = format!("__it_rsd_{}", id);
                let hd_var = format!("__it_rsh_{}", id);
                let tl_var = format!("__it_rst_{}", id);
                pre.extend(lex_pre_tokens(&format!("let mut {}: &str = (", rem_var)).unwrap());
                pre.extend(src.recv_toks.iter().cloned());
                pre.extend(lex_pre_tokens(&format!(").as_str(); let mut {}: bool = false;", done_var)).unwrap());
                let pat_toks = src.extra_arg.as_deref().unwrap_or(&[]);
                let p_var = format!("__it_rsp_{}", id);
                let mut body_head =
                    lex_pre_tokens(&format!("let {}: &str = match {}.rsplit_once(", init_var, rem_var)).unwrap();
                body_head.extend_from_slice(pat_toks);
                body_head.extend(
                    lex_pre_tokens(&format!(
                        ") {{ Some({}) => {{ let ({}, {}) = {}; {} = {}; {} }}, None => {{ {} = true; {} }} }};",
                        p_var, hd_var, tl_var, p_var, rem_var, hd_var, tl_var, done_var, rem_var
                    ))
                    .unwrap(),
                );
                PreparedDriver {
                    init_val: IterVal::Var(init_var, false),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::ZipCharWhile {
                        cond: lex_pre_tokens(&format!("!{}", done_var)).unwrap(),
                        body_head,
                        outer_lbl,
                    },
                }
            } else {
                PreparedDriver {
                    init_val: IterVal::Var(init_var.clone(), src.kind.is_ref_item()),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::SingleFor {
                        init_var,
                        source_toks: src.source_toks.clone(),
                        body_head: Vec::new(),
                        outer_lbl,
                    },
                }
            }
        }
        IterDriver::Chain(srcs) => {
            let init_var = format!("__it_{}", *uid);
            let lbl = match user_label {
                Some(l) => l.to_string(),
                None => format!("'__it_ch_{}", *uid),
            };
            *uid += 1;
            let mut sources: Vec<(Vec<PreTok>, Vec<PreTok>)> = Vec::with_capacity(srcs.len());
            let mut init_val = IterVal::Var(init_var.clone(), srcs[0].kind.is_ref_item());
            for (si, s) in srcs.iter().enumerate() {
                if s.kind.is_btree_kind() {
                    let idx_v = format!("__it_ci_{}_{}", si, *uid);
                    let mut range_toks = vec![PreTok::synth(PreTokKind::LParen, "(")];
                    range_toks.extend(lex_pre_tokens("0usize..").unwrap());
                    range_toks.extend(s.recv_toks.iter().cloned());
                    range_toks.extend(lex_pre_tokens(".len())").unwrap());
                    if s.is_rev {
                        range_toks.extend(lex_pre_tokens(".rev()").unwrap());
                    }
                    let mut head = Vec::new();
                    match s.kind {
                        IterBaseKind::BTreeMapKeys => {
                            let kv = format!("__it_cbkv_{}_{}", si, *uid);
                            head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(
                                lex_pre_tokens(&format!(
                                    ".__eris_key_opt_at({}).unwrap(); let {} = &{};",
                                    idx_v, init_var, kv
                                ))
                                .unwrap(),
                            );
                        }
                        IterBaseKind::BTreeMapValues => {
                            head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_v)).unwrap());
                        }
                        IterBaseKind::BTreeSetIter => {
                            head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                            head.extend(s.recv_toks.iter().cloned());
                            head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_v)).unwrap());
                        }
                        _ => {}
                    }
                    // Store idx_v as init_var override via empty-marker? Simpler: reuse `init_var` in a nested `for`!
                    // Actually, bind `let __it_X = ...` inside `for __it_ci in 0..len`: put `idx_v` by encoding in head!
                    let mut src_for = vec![PreTok::ident(&idx_v), PreTok::ident("in")];
                    src_for.extend(range_toks);
                    sources.push((src_for, head));
                    init_val = IterVal::Var(init_var.clone(), true);
                } else {
                    let mut src_for = vec![PreTok::ident(&init_var), PreTok::ident("in")];
                    src_for.extend(s.source_toks.iter().cloned());
                    sources.push((src_for, Vec::new()));
                }
            }
            PreparedDriver {
                init_val,
                break_lbl: Some(lbl.clone()),
                loop_kind: PreparedLoopKind::ChainFor { init_var, sources, lbl },
            }
        }
        IterDriver::Zip(lhs, rhs) => {
            let zid = *uid;
            *uid += 1;
            let idx_var = format!("__it_zi_{}", zid);
            let outer_lbl = make_outer_lbl(uid);
            let has_chars = matches!(lhs.kind, IterBaseKind::Chars) || matches!(rhs.kind, IterBaseKind::Chars);
            if !has_chars {
                let min_var = format!("__it_zn_{}", zid);
                let plan_a = prepare_zip_side(lhs, &idx_var, Some(&min_var), uid, pre);
                let plan_b = prepare_zip_side(rhs, &idx_var, Some(&min_var), uid, pre);
                let la = plan_a.len_var.as_ref().unwrap();
                let lb = plan_b.len_var.as_ref().unwrap();
                pre.extend(
                    lex_pre_tokens(&format!(
                        "let {}: usize = if {} < {} {{ {} }} else {{ {} }};",
                        min_var, la, lb, la, lb
                    ))
                    .unwrap(),
                );
                let mut body_head = plan_a.body_head;
                body_head.extend(plan_b.body_head);
                PreparedDriver {
                    init_val: IterVal::Pair(
                        Box::new(IterVal::Var(plan_a.elem_var, plan_a.is_ref)),
                        Box::new(IterVal::Var(plan_b.elem_var, plan_b.is_ref)),
                    ),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::ZipRangeFor { idx_var, min_len_var: min_var, body_head, outer_lbl },
                }
            } else {
                let plan_a = prepare_zip_side(lhs, &idx_var, None, uid, pre);
                let plan_b = prepare_zip_side(rhs, &idx_var, None, uid, pre);
                let need_idx = plan_a.len_var.is_some() || plan_b.len_var.is_some();
                if need_idx {
                    pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0usize;", idx_var)).unwrap());
                }
                let mut cond_parts: Vec<String> = Vec::new();
                for pl in [&plan_a, &plan_b] {
                    if let Some((ref bv, ref pv)) = pl.char_cursor {
                        cond_parts.push(format!("{} < {}.len()", pv, bv));
                    } else if let Some(ref lv) = pl.len_var {
                        cond_parts.push(format!("{} < {}", idx_var, lv));
                    }
                }
                let cond = lex_pre_tokens(&cond_parts.join(" && ")).unwrap();
                let mut body_head = plan_a.body_head;
                body_head.extend(plan_b.body_head);
                if need_idx {
                    body_head.extend(lex_pre_tokens(&format!("{} += 1usize;", idx_var)).unwrap());
                }
                PreparedDriver {
                    init_val: IterVal::Pair(
                        Box::new(IterVal::Var(plan_a.elem_var, plan_a.is_ref)),
                        Box::new(IterVal::Var(plan_b.elem_var, plan_b.is_ref)),
                    ),
                    break_lbl: outer_lbl.clone(),
                    loop_kind: PreparedLoopKind::ZipCharWhile { cond, body_head, outer_lbl },
                }
            }
        }
    }
}

pub(crate) fn emit_prepared_driver_loops(
    loop_kind: PreparedLoopKind,
    label_toks: &[PreTok],
    body_toks: Vec<PreTok>,
    out: &mut Vec<PreTok>,
) {
    let emit_lbl = |out: &mut Vec<PreTok>, outer_lbl: Option<String>| {
        if !label_toks.is_empty() {
            out.extend_from_slice(label_toks);
        } else if let Some(lbl) = outer_lbl {
            out.push(PreTok::synth(PreTokKind::Lifetime, &lbl));
            out.push(PreTok::punct(":"));
        }
    };
    match loop_kind {
        PreparedLoopKind::SingleFor { init_var, source_toks, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.push(PreTok::ident("for"));
            out.push(PreTok::ident(&init_var));
            out.push(PreTok::ident("in"));
            out.extend(source_toks);
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ChainFor { init_var: _, sources, lbl } => {
            out.push(PreTok::synth(PreTokKind::Lifetime, &lbl));
            out.push(PreTok::punct(":"));
            out.push(PreTok::ident("loop"));
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            for (src_for, head) in sources {
                out.push(PreTok::ident("for"));
                out.extend(src_for);
                out.push(PreTok::synth(PreTokKind::LBrace, "{"));
                out.extend(head);
                out.extend(body_toks.iter().cloned());
                out.push(PreTok::synth(PreTokKind::RBrace, "}"));
            }
            out.push(PreTok::ident("break"));
            out.push(PreTok::punct(";"));
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ZipRangeFor { idx_var, min_len_var, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.extend(lex_pre_tokens(&format!("for {} in 0usize..{}", idx_var, min_len_var)).unwrap());
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
        PreparedLoopKind::ZipCharWhile { cond, body_head, outer_lbl } => {
            emit_lbl(out, outer_lbl);
            out.push(PreTok::ident("while"));
            out.extend(cond);
            out.push(PreTok::synth(PreTokKind::LBrace, "{"));
            out.extend(body_head);
            out.extend(body_toks);
            out.push(PreTok::synth(PreTokKind::RBrace, "}"));
        }
    }
}

/// Lower a parsed consumer iterator chain into a self-contained `{ ... }` block expression.
pub(crate) fn lower_iter_consumer_chain(
    chain: &ParsedIterChain,
    hint_ty: Option<&[PreTok]>,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Vec<PreTok> {
    let mut pre: Vec<PreTok> = Vec::new();
    let mut loop_body: Vec<PreTok> = Vec::new();
    let needs_lbl = chain_needs_nested_break_label(chain);
    let prep = prepare_driver(&chain.driver, None, needs_lbl, uid, &mut pre);
    let break_lbl = prep.break_lbl.as_deref();
    let brk = match break_lbl {
        Some(l) => format!("break {};", l),
        None => "break;".to_string(),
    };
    let (cur_val, was_mapped, open_nested) =
        emit_iter_adapters(chain, prep.init_val, break_lbl, uid, &mut pre, &mut loop_body);
    let cur_is_ref = cur_val.is_ref();

    let mut post: Vec<PreTok> = Vec::new();
    let consumer = chain.consumer.as_ref().expect("consumer required");

    match consumer {
        IterConsumer::Sum(tf) | IterConsumer::Product(tf) => {
            let is_prod = matches!(consumer, IterConsumer::Product(_));
            let acc = format!("__it_acc_{}", *uid);
            *uid += 1;
            let ty_toks: Vec<PreTok> = tf.clone().or_else(|| hint_ty.map(|h| h.to_vec())).unwrap_or_else(|| {
                lex_pre_tokens(if was_mapped { "i64" } else { chain.driver.base_kind().default_elem_ty() }).unwrap()
            });
            let is_f = ty_toks.len() == 1 && (ty_toks[0].is_ident("f64") || ty_toks[0].is_ident("f32"));
            let init_lit = match (is_prod, is_f) {
                (false, false) => "0",
                (false, true) => "0.0",
                (true, false) => "1",
                (true, true) => "1.0",
            };
            pre.extend(lex_pre_tokens(&format!("let mut {}: ", acc)).unwrap());
            pre.extend(ty_toks);
            pre.extend(lex_pre_tokens(&format!(" = {};", init_lit)).unwrap());
            let op = if is_prod { "*=" } else { "+=" };
            let deref = if cur_is_ref { "*" } else { "" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            loop_body.extend(lex_pre_tokens(&format!("{} {} {}{};", acc, op, deref, cv_name)).unwrap());
            post.push(PreTok::ident(&acc));
        }
        IterConsumer::Count => {
            let cnt = format!("__it_cnt_{}", *uid);
            *uid += 1;
            pre.extend(lex_pre_tokens(&format!("let mut {}: usize = 0;", cnt)).unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} += 1;", cnt)).unwrap());
            post.push(PreTok::ident(&cnt));
        }
        IterConsumer::Any(cl) | IterConsumer::All(cl) => {
            let is_all = matches!(consumer, IterConsumer::All(_));
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!("let mut {}: bool = {};", res, if is_all { "true" } else { "false" })).unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            if is_all {
                loop_body.extend(lex_pre_tokens(&format!("}}; if !{} {{ {} = false; {} }}", pv, res, brk)).unwrap());
            } else {
                loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = true; {} }}", pv, res, brk)).unwrap());
            }
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Position(cl) => {
            let res = format!("__it_res_{}", *uid);
            let pos = format!("__it_pos_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            pre.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: Option<usize> = Option::<usize>::None; let mut {}: usize = 0;",
                    res, pos
                ))
                .unwrap(),
            );
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = Option::<usize>::Some({}); {} }} {} += 1;",
                    pv, res, pos, brk, pos
                ))
                .unwrap(),
            );
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Find(cl) => {
            let res = format!("__it_res_{}", *uid);
            let pv = format!("__it_p_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", pv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {} = Option::<", pv, res)).unwrap());
            loop_body.extend(ty_toks.iter().cloned());
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} }}", brk)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Fold(init_expr, cl) => {
            // Tuple-SROA fast path: `fold((e0, e1, ...), |(p0, p1, ...), x| (r0, r1, ...))`
            // compiles to zero-allocation scalar register accumulators!
            let sroa_init = split_paren_tuple(init_expr);
            let sroa_pats = split_paren_tuple(&cl.params[0]);
            let sroa_body = split_paren_tuple(&cl.body);
            if let (Some(inits), Some(pats), Some(res_exprs)) = (sroa_init, sroa_pats, sroa_body)
                && inits.len() == pats.len()
                && inits.len() == res_exprs.len()
            {
                let id = *uid;
                *uid += 1;
                let hint_elems = hint_ty.and_then(split_paren_tuple);
                let mut acc_names = Vec::with_capacity(inits.len());
                for (k, ie) in inits.iter().enumerate() {
                    let av = format!("__it_acc_{}_{}", id, k);
                    pre.extend(lex_pre_tokens(&format!("let mut {}", av)).unwrap());
                    if let Some(ref hes) = hint_elems
                        && k < hes.len()
                    {
                        pre.push(PreTok::punct(":"));
                        pre.extend(hes[k].iter().cloned());
                    }
                    pre.extend(lex_pre_tokens(" = (").unwrap());
                    pre.extend(ie.iter().cloned());
                    pre.extend(lex_pre_tokens(");").unwrap());
                    acc_names.push(av);
                }
                loop_body.push(PreTok::synth(PreTokKind::LBrace, "{"));
                for (k, pat) in pats.iter().enumerate() {
                    emit_iter_val_bind(pat, &IterVal::Var(acc_names[k].clone(), false), false, &mut loop_body);
                }
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                let mut nx_names = Vec::with_capacity(res_exprs.len());
                for (k, re) in res_exprs.iter().enumerate() {
                    let nv = format!("__it_nx_{}_{}", id, k);
                    loop_body.extend(lex_pre_tokens(&format!("let {} = (", nv)).unwrap());
                    loop_body.extend(re.iter().cloned());
                    loop_body.extend(lex_pre_tokens(");").unwrap());
                    nx_names.push(nv);
                }
                for k in 0..acc_names.len() {
                    loop_body.extend(lex_pre_tokens(&format!("{} = {};", acc_names[k], nx_names[k])).unwrap());
                }
                loop_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
                post.push(PreTok::synth(PreTokKind::LParen, "("));
                for (k, av) in acc_names.iter().enumerate() {
                    if k > 0 {
                        post.push(PreTok::punct(","));
                    }
                    post.push(PreTok::ident(av));
                }
                post.push(PreTok::synth(PreTokKind::RParen, ")"));
            } else {
                let acc = format!("__it_acc_{}", *uid);
                *uid += 1;
                pre.extend(lex_pre_tokens(&format!("let mut {}", acc)).unwrap());
                if let Some(ht) = hint_ty {
                    pre.push(PreTok::punct(":"));
                    pre.extend(ht.iter().cloned());
                }
                pre.extend(lex_pre_tokens(" = (").unwrap());
                pre.extend(init_expr.iter().cloned());
                pre.extend(lex_pre_tokens(");").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{} = {{", acc)).unwrap());
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(acc.clone(), false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &cur_val, false, &mut loop_body);
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("};").unwrap());
                post.push(PreTok::ident(&acc));
            }
        }
        IterConsumer::Reduce(cl) => {
            let id = *uid;
            *uid += 1;
            let res = format!("__it_res_{}", id);
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            if is_known_scalar_ty(&ty_toks) {
                let has = format!("__it_has_{}", id);
                let acc = format!("__it_acc_{}", id);
                let cur = format!("__it_cur_{}", id);
                let zero = ty_default_zero_str(&ty_toks);
                pre.extend(lex_pre_tokens(&format!("let mut {} = false; let mut {}: ", has, acc)).unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens(&format!(" = {};", zero)).unwrap());
                loop_body.extend(lex_pre_tokens(&format!("let {} = ", cur)).unwrap());
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "; if !{} {{ {} = {}; {} = true; }} else {{ {} = {{",
                        has, acc, cur, has, acc
                    ))
                    .unwrap(),
                );
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(acc.clone(), false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &IterVal::Var(cur.clone(), false), false, &mut loop_body);
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("}; }").unwrap());
                post.extend(lex_pre_tokens(&format!("if {} {{ Option::<", has)).unwrap());
                post.extend(ty_toks.iter().cloned());
                post.extend(lex_pre_tokens(&format!(">::Some({}) }} else {{ Option::<", acc)).unwrap());
                post.extend(ty_toks);
                post.extend(lex_pre_tokens(">::None }").unwrap());
            } else {
                let prev = format!("__it_prev_{}", id);
                let cur = format!("__it_cur_{}", id);
                let nv = format!("__it_nv_{}", id);
                pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens("> = Option::<").unwrap());
                pre.extend(ty_toks.iter().cloned());
                pre.extend(lex_pre_tokens(">::None;").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("let {} = ", cur)).unwrap());
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("; {} = match {} {{ Option::<", res, res)).unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}) => {{", prev)).unwrap());
                emit_iter_val_bind(&cl.params[0], &IterVal::Var(prev, false), false, &mut loop_body);
                emit_iter_val_bind(&cl.params[1], &IterVal::Var(cur.clone(), false), false, &mut loop_body);
                loop_body.extend(lex_pre_tokens(&format!("let {} = {{", nv)).unwrap());
                emit_closure_eval_block(&cl.body, &mut loop_body);
                loop_body.extend(lex_pre_tokens("}; Option::<").unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}) }}, Option::<", nv)).unwrap());
                loop_body.extend(ty_toks.iter().cloned());
                loop_body.extend(lex_pre_tokens(">::None => Option::<").unwrap());
                loop_body.extend(ty_toks);
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}), }};", cur)).unwrap());
                post.push(PreTok::ident(&res));
            }
        }
        IterConsumer::Partition(tf, cl) => {
            let id = *uid;
            *uid += 1;
            let pt = format!("__it_pt_{}", id);
            let pf = format!("__it_pf_{}", id);
            let pk = format!("__it_pk_{}", id);
            let tf_elem = tf.as_deref().and_then(|t| {
                let parts = split_top_level_commas(t);
                parts.first().and_then(|p| extract_vec_inner_ty(p))
            });
            let (ht_a, _) = extract_pair_vec_tys(hint_ty);
            let elem_ty = tf_elem.or(ht_a).unwrap_or_else(|| {
                let d = cur_val.default_ty_toks(&chain.driver, was_mapped);
                if cur_is_ref && d.first().is_some_and(|t| t.is_punct("&")) { d[1..].to_vec() } else { d }
            });
            let elem_is_ref = elem_ty.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", pt)).unwrap());
            pre.extend(elem_ty.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::new(); let mut {} = Vec::<", pf)).unwrap());
            pre.extend(elem_ty);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("let {}: bool = {{", pk)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens(&format!("}}; if {} {{ {}.push(", pk, pt)).unwrap());
            if cur_is_ref && !elem_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); }} else {{ {}.push(", pf)).unwrap());
            if cur_is_ref && !elem_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens("); }").unwrap());
            post.extend(lex_pre_tokens(&format!("({}, {})", pt, pf)).unwrap());
        }
        IterConsumer::Unzip(tf) => {
            let id = *uid;
            *uid += 1;
            let ua = format!("__it_ua_{}", id);
            let ub = format!("__it_ub_{}", id);
            let (tf_a, tf_b) = if let Some(t) = tf.as_deref() {
                let parts = split_top_level_commas(t);
                if parts.len() == 4 {
                    (extract_vec_inner_ty(&parts[2]), extract_vec_inner_ty(&parts[3]))
                } else if parts.len() == 2 {
                    (extract_vec_inner_ty(&parts[0]), extract_vec_inner_ty(&parts[1]))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };
            let (ht_a, ht_b) = extract_pair_vec_tys(hint_ty);
            let (def_a, def_b) = split_paren_tuple(&cur_val.default_ty_toks(&chain.driver, was_mapped))
                .and_then(|mut v| (v.len() == 2).then(|| (v.remove(0), v.remove(0))))
                .unwrap_or_else(|| (vec![PreTok::ident("i64")], vec![PreTok::ident("i64")]));
            let ty_a = tf_a.or(ht_a).unwrap_or(def_a);
            let ty_b = tf_b.or(ht_b).unwrap_or(def_b);
            let a_is_ref = ty_a.first().is_some_and(|t| t.is_punct("&"));
            let b_is_ref = ty_b.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", ua)).unwrap());
            pre.extend(ty_a);
            pre.extend(lex_pre_tokens(&format!(">::new(); let mut {} = Vec::<", ub)).unwrap());
            pre.extend(ty_b);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            if let IterVal::Pair(ref lhs, ref rhs) = cur_val {
                loop_body.extend(lex_pre_tokens(&format!("{}.push(", ua)).unwrap());
                if lhs.is_ref() && !a_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(lhs.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("); {}.push(", ub)).unwrap());
                if rhs.is_ref() && !b_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(rhs.materialize_expr());
                loop_body.extend(lex_pre_tokens(");").unwrap());
            } else {
                let ea = format!("__it_ea_{}", id);
                let eb = format!("__it_eb_{}", id);
                loop_body.extend(lex_pre_tokens(&format!("let ({}, {}) = ", ea, eb)).unwrap());
                if cur_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("; {}.push({}); {}.push({});", ua, ea, ub, eb)).unwrap());
            }
            post.extend(lex_pre_tokens(&format!("({}, {})", ua, ub)).unwrap());
        }
        IterConsumer::ForEach(cl) => {
            loop_body.extend(lex_pre_tokens("{").unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, false, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(lex_pre_tokens("; }").unwrap());
        }
        IterConsumer::Collect(tf) => {
            let out_v = format!("__it_col_{}", *uid);
            *uid += 1;
            let target = tf.as_deref().or(hint_ty);
            let is_string = target.is_some_and(|t| t.len() == 1 && t[0].is_ident("String"));
            if is_string {
                pre.extend(lex_pre_tokens(&format!("let mut {} = String::new();", out_v)).unwrap());
                let is_str_elem = !was_mapped
                    && matches!(
                        chain.driver.base_kind(),
                        IterBaseKind::Lines
                            | IterBaseKind::SplitWhitespace
                            | IterBaseKind::Split
                            | IterBaseKind::RSplit
                    );
                let cv_name = cur_val.var_name().unwrap_or("__it_0");
                if is_str_elem {
                    loop_body.extend(lex_pre_tokens(&format!("{}.push_str({});", out_v, cv_name)).unwrap());
                } else {
                    loop_body.extend(lex_pre_tokens(&format!("{}.push({});", out_v, cv_name)).unwrap());
                }
            } else {
                let elem_ty = target
                    .and_then(extract_vec_inner_ty)
                    .unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
                let elem_is_ref = elem_ty.first().is_some_and(|t| t.is_punct("&"));
                pre.extend(lex_pre_tokens(&format!("let mut {} = Vec::<", out_v)).unwrap());
                pre.extend(elem_ty);
                pre.extend(lex_pre_tokens(">::new();").unwrap());
                loop_body.extend(lex_pre_tokens(&format!("{}.push(", out_v)).unwrap());
                if cur_is_ref && !elem_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(");").unwrap());
            }
            post.push(PreTok::ident(&out_v));
        }
        IterConsumer::Min | IterConsumer::Max => {
            let is_max = matches!(consumer, IterConsumer::Max);
            let res = format!("__it_res_{}", *uid);
            let has = format!("__it_has_{}", *uid);
            let best = format!("__it_best_{}", *uid);
            let vv = format!("__it_v_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            let val_ty: Vec<PreTok> = if out_is_ref {
                let skip = if ty_toks.len() > 1 && ty_toks[1].is_ident("mut") { 2 } else { 1 };
                ty_toks[skip..].to_vec()
            } else {
                ty_toks.clone()
            };
            let zero = ty_default_zero_str(&val_ty);
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {} = false; let mut {}: ", has, best)).unwrap());
            pre.extend(val_ty);
            pre.extend(lex_pre_tokens(&format!(" = {};", zero)).unwrap());
            let deref = if cur_is_ref { "*" } else { "" };
            let cmp = if is_max { ">" } else { "<" };
            let cv_name = cur_val.var_name().unwrap_or("__it_0");
            if out_is_ref {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = Option::<",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, res
                    ))
                    .unwrap(),
                );
                loop_body.extend(ty_toks);
                loop_body.extend(lex_pre_tokens(&format!(">::Some({}); {} = true; }}", cv_name, has)).unwrap());
                post.push(PreTok::ident(&res));
            } else {
                loop_body.extend(
                    lex_pre_tokens(&format!(
                        "let {} = {}{}; if !{} || {} {} {} {{ {} = {}; {} = true; }}",
                        vv, deref, cv_name, has, vv, cmp, best, best, vv, has
                    ))
                    .unwrap(),
                );
                post.extend(lex_pre_tokens(&format!("if {} {{ {} = Option::<", has, res)).unwrap());
                post.extend(ty_toks);
                post.extend(lex_pre_tokens(&format!(">::Some({}); }} {}", best, res)).unwrap());
            }
        }
        IterConsumer::MinByKey(cl) | IterConsumer::MaxByKey(cl) => {
            let is_max = matches!(consumer, IterConsumer::MaxByKey(_));
            let id = *uid;
            *uid += 1;
            let res = format!("__it_res_{}", id);
            let has = format!("__it_has_{}", id);
            let bk = format!("__it_bk_{}", id);
            let kv = format!("__it_k_{}", id);
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            let out_is_ref = ty_toks.first().is_some_and(|t| t.is_punct("&"));
            let is_float_key =
                cl.body.iter().any(|t| (t.kind == PreTokKind::Int && t.text.contains('.')) || t.is_ident("f64"));
            let init_key = if is_float_key { "0.0" } else { "0" };
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(
                lex_pre_tokens(&format!(">::None; let mut {} = false; let mut {} = {};", has, bk, init_key)).unwrap(),
            );
            let cmp = if is_max { ">=" } else { "<" };
            loop_body.extend(lex_pre_tokens(&format!("let {} = {{", kv)).unwrap());
            emit_iter_val_bind(&cl.params[0], &cur_val, true, &mut loop_body);
            emit_closure_eval_block(&cl.body, &mut loop_body);
            loop_body.extend(
                lex_pre_tokens(&format!(
                    "}}; if !{} || {} {} {} {{ {} = {}; {} = Option::<",
                    has, kv, cmp, bk, bk, kv, res
                ))
                .unwrap(),
            );
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            if cur_is_ref && !out_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} = true; }}", has)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Nth(n_expr) => {
            let res = format!("__it_res_{}", *uid);
            let rem = format!("__it_rem_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(">::None; let mut {}: usize = (", rem)).unwrap());
            pre.extend(n_expr.iter().cloned());
            pre.extend(lex_pre_tokens(") as usize;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("if {} == 0 {{ {} = Option::<", rem, res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(&format!("); {} }} {} -= 1;", brk, rem)).unwrap());
            post.push(PreTok::ident(&res));
        }
        IterConsumer::Last => {
            let res = format!("__it_res_{}", *uid);
            *uid += 1;
            let ty_toks =
                extract_option_inner_ty(hint_ty).unwrap_or_else(|| cur_val.default_ty_toks(&chain.driver, was_mapped));
            pre.extend(lex_pre_tokens(&format!("let mut {}: Option<", res)).unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens("> = Option::<").unwrap());
            pre.extend(ty_toks.iter().cloned());
            pre.extend(lex_pre_tokens(">::None;").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{} = Option::<", res)).unwrap());
            loop_body.extend(ty_toks);
            loop_body.extend(lex_pre_tokens(">::Some(").unwrap());
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(");").unwrap());
            post.push(PreTok::ident(&res));
        }
    }

    for _ in 0..open_nested {
        loop_body.push(PreTok::synth(PreTokKind::RBrace, "}"));
    }
    let lowered_body = desugar_iter_block(&loop_body, uid, col_kinds);
    let mut out = Vec::new();
    out.push(PreTok::synth(PreTokKind::LBrace, "{"));
    out.extend(pre);
    emit_prepared_driver_loops(prep.loop_kind, &[], lowered_body, &mut out);
    out.extend(post);
    out.push(PreTok::synth(PreTokKind::RBrace, "}"));
    out
}
