//! Driver loop synthesis (`SingleFor`, `ChainFor`, `ZipRangeFor`, `ZipCharWhile`, `BTree*`, `CharIndices`, `RSplit`, `SplitN`, `RSplitN`).

use super::lower_helpers::prepare_zip_side;
use super::{IterBaseKind, IterDriver, IterVal, SimpleIterSrc};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, split_iter_call_args};

/// Normalize a single `char` literal pattern (`','`) to a `&str` literal (`","`) for `split_once`/`rsplit_once`.
fn pat_as_str_toks(pat: &[PreTok]) -> Vec<PreTok> {
    if pat.len() == 1 && pat[0].kind == PreTokKind::Char && pat[0].text.len() >= 2 {
        let inner = &pat[0].text[1..pat[0].text.len() - 1];
        let escaped = if inner == "\"" { "\\\"" } else { inner };
        return vec![PreTok::synth(PreTokKind::String, format!("\"{}\"", escaped))];
    }
    pat.to_vec()
}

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
                let pat_toks = pat_as_str_toks(src.extra_arg.as_deref().unwrap_or(&[]));
                let p_var = format!("__it_rsp_{}", id);
                let mut body_head =
                    lex_pre_tokens(&format!("let {}: &str = match {}.rsplit_once(", init_var, rem_var)).unwrap();
                body_head.extend(pat_toks);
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
            } else if matches!(src.kind, IterBaseKind::SplitN | IterBaseKind::RSplitN) {
                let is_rev_sn = src.kind == IterBaseKind::RSplitN;
                let id = *uid;
                *uid += 1;
                let rem_var = format!("__it_snr_{}", id);
                let left_var = format!("__it_snl_{}", id);
                let done_var = format!("__it_snd_{}", id);
                let hd_var = format!("__it_snh_{}", id);
                let tl_var = format!("__it_snt_{}", id);
                let p_var = format!("__it_snp_{}", id);
                let parts = split_iter_call_args(src.extra_arg.as_deref().unwrap_or(&[]));
                let n_toks = parts.first().map(|v| v.as_slice()).unwrap_or(&[]);
                let pat_toks = pat_as_str_toks(parts.get(1).map(|v| v.as_slice()).unwrap_or(&[]));
                pre.extend(lex_pre_tokens(&format!("let mut {}: &str = (", rem_var)).unwrap());
                pre.extend(src.recv_toks.iter().cloned());
                pre.extend(lex_pre_tokens(&format!(").as_str(); let mut {}: usize = (", left_var)).unwrap());
                pre.extend_from_slice(n_toks);
                pre.extend(
                    lex_pre_tokens(&format!(") as usize; let mut {}: bool = {} == 0;", done_var, left_var)).unwrap(),
                );
                let split_fn = if is_rev_sn { "rsplit_once" } else { "split_once" };
                let (next_rem, yield_v) = if is_rev_sn { (&hd_var, &tl_var) } else { (&tl_var, &hd_var) };
                let mut body_head = lex_pre_tokens(&format!(
                    "let {}: &str = if {} == 1 {{ {} = true; {} }} else {{ match {}.{}(",
                    init_var, left_var, done_var, rem_var, rem_var, split_fn
                ))
                .unwrap();
                body_head.extend(pat_toks);
                body_head.extend(
                    lex_pre_tokens(&format!(
                        ") {{ Some({}) => {{ let ({}, {}) = {}; {} = {}; {} -= 1; {} }}, None => {{ {} = true; {} }} }} }};",
                        p_var, hd_var, tl_var, p_var, rem_var, next_rem, left_var, yield_v, done_var, rem_var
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
