//! Extended iterator source lowering (`SliceRSplit`, `SliceSplitInclusive`, `StrDrain`, `MatchIndices`,
//! `HashMap`/`HashSet` iteration, `HashSet`/`BTreeSet` set algebra), collection `.retain(...)`,
//! and `.collect()` into `Vec`/`String`/`HashSet`/`BTreeSet`/`HashMap`/`BTreeMap`.

use std::collections::HashMap;

use super::lower::{PreparedDriver, PreparedLoopKind, emit_bind_as_slice, emit_vec_drain_call, pat_as_str_toks};
use super::lower_helpers::{emit_closure_eval_block, emit_iter_pat_bind, emit_iter_val_bind, extract_vec_inner_ty};
use super::parse::parse_iter_closure;
use super::{IterBaseKind, IterClosure, IterDriver, IterVal, SimpleIterSrc};
use crate::modules::pretok::{PreTok, PreTokKind, lex_pre_tokens, split_top_level_commas};

/// Lower extended M36 iterator sources into `PreparedDriver` (`Some`), or `None` if handled by `lower.rs`.
pub(super) fn try_prepare_ext_driver(
    src: &SimpleIterSrc,
    init_var: String,
    outer_lbl: Option<String>,
    user_label: Option<&str>,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
) -> Option<PreparedDriver> {
    match src.kind {
        IterBaseKind::SliceRSplit => {
            let id = *uid;
            *uid += 1;
            let (s_var, end_var, done_var, idx_var, fnd_var, el_var, pv_var) = (
                format!("__it_srs_{}", id),
                format!("__it_sre_{}", id),
                format!("__it_srd_{}", id),
                format!("__it_sri_{}", id),
                format!("__it_srf_{}", id),
                format!("__it_srx_{}", id),
                format!("__it_srv_{}", id),
            );
            emit_bind_as_slice(&src.recv_toks, &s_var, id, pre);
            pre.extend(
                lex_pre_tokens(&format!(
                    "let mut {}: usize = {}.len(); let mut {}: bool = false;",
                    end_var, s_var, done_var
                ))
                .unwrap(),
            );
            let cl = parse_iter_closure(src.extra_arg.as_deref().unwrap_or(&[])).unwrap();
            let mut body_head = lex_pre_tokens(&format!(
                "let mut {}: usize = {}; let mut {}: bool = false; while {} > 0usize {{ {} -= 1usize; let {} = &{}[{}]; let {}: bool = {{",
                idx_var, end_var, fnd_var, idx_var, idx_var, el_var, s_var, idx_var, pv_var
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &el_var, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; if {} {{ {} = true; break; }} }} let {} = if {} {{ &{}[{} + 1usize..{}] }} else {{ &{}[0usize..{}] }}; if {} {{ {} = {}; }} else {{ {} = true; }}",
                    pv_var, fnd_var, init_var, fnd_var, s_var, idx_var, end_var, s_var, end_var, fnd_var, end_var, idx_var, done_var
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", done_var)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::SliceSplitInclusive => {
            let id = *uid;
            *uid += 1;
            let (s_var, len_var, pos_var, st_var, el_var, pv_var) = (
                format!("__it_sis_{}", id),
                format!("__it_sil_{}", id),
                format!("__it_sip_{}", id),
                format!("__it_sib_{}", id),
                format!("__it_sie_{}", id),
                format!("__it_siv_{}", id),
            );
            emit_bind_as_slice(&src.recv_toks, &s_var, id, pre);
            pre.extend(
                lex_pre_tokens(&format!(
                    "let {}: usize = {}.len(); let mut {}: usize = 0usize;",
                    len_var, s_var, pos_var
                ))
                .unwrap(),
            );
            let cl = parse_iter_closure(src.extra_arg.as_deref().unwrap_or(&[])).unwrap();
            let mut body_head = lex_pre_tokens(&format!(
                "let {}: usize = {}; while {} < {} {{ let {} = &{}[{}]; let {}: bool = {{",
                st_var, pos_var, pos_var, len_var, el_var, s_var, pos_var, pv_var
            ))
            .unwrap();
            emit_iter_pat_bind(&cl.params[0], &el_var, None, false, &mut body_head);
            emit_closure_eval_block(&cl.body, &mut body_head);
            body_head.extend(
                lex_pre_tokens(&format!(
                    "}}; {} += 1usize; if {} {{ break; }} }} let {} = &{}[{}..{}];",
                    pos_var, pv_var, init_var, s_var, st_var, pos_var
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("{} < {}", pos_var, len_var)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::StrDrain => {
            let id = *uid;
            *uid += 1;
            let dr_var = format!("__it_sdr_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = ", dr_var)).unwrap());
            let range_toks = src.extra_arg.as_deref().unwrap_or(&[]);
            if !emit_vec_drain_call(&src.recv_toks, range_toks, pre) {
                pre.extend(src.recv_toks.iter().cloned());
                pre.extend(lex_pre_tokens(".__eris_drain_from(0usize)").unwrap());
            }
            pre.push(PreTok::punct(";"));
            let src_toks = if src.is_rev {
                lex_pre_tokens(&format!("{}.as_str().chars().rev()", dr_var)).unwrap()
            } else {
                lex_pre_tokens(&format!("{}.as_str().chars()", dr_var)).unwrap()
            };
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var.clone(), false),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var,
                    source_toks: src_toks,
                    body_head: Vec::new(),
                    outer_lbl,
                },
            })
        }
        IterBaseKind::MatchIndices => {
            let id = *uid;
            *uid += 1;
            let (s_var, p_var, sl_var, pl_var, pos_var, done_var, i_var, m_var, b_var, hit_var, rel_var) = (
                format!("__it_mis_{}", id),
                format!("__it_mip_{}", id),
                format!("__it_misl_{}", id),
                format!("__it_mipl_{}", id),
                format!("__it_mipos_{}", id),
                format!("__it_mid_{}", id),
                format!("__it_mii_{}", id),
                format!("__it_mim_{}", id),
                format!("__it_mib_{}", id),
                format!("__it_mih_{}", id),
                format!("__it_mir_{}", id),
            );
            let pat_toks = pat_as_str_toks(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(&format!("let {}: &str = (", s_var)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(lex_pre_tokens(&format!(").as_str(); let {}: &str = ", p_var)).unwrap());
            pre.extend(pat_toks);
            pre.extend(
                lex_pre_tokens(&format!(
                    "; let {}: usize = {}.len(); let {}: usize = {}.len(); let mut {}: usize = 0usize; let mut {}: bool = false;",
                    sl_var, s_var, pl_var, p_var, pos_var, done_var
                ))
                .unwrap(),
            );
            let body_head = lex_pre_tokens(&format!(
                "let mut {}: usize = 0usize; let mut {}: &str = \"\"; \
                 if {} == 0usize {{ \
                     {} = {}; {} = \"\"; \
                     if {} >= {} {{ {} = true; }} else {{ \
                         let {}: u8 = {}.as_bytes()[{}]; \
                         {} += if {} < 128u8 {{ 1usize }} else if {} < 224u8 {{ 2usize }} else if {} < 240u8 {{ 3usize }} else {{ 4usize }}; \
                     }} \
                 }} else {{ \
                     let {} = (&{}[{}..{}]).find({}); \
                     if let Some({}) = {} {{ \
                         {} = {} + {}; {} = &{}[{}..{} + {}]; {} = {} + {}; \
                     }} else {{ {} = true; continue; }} \
                 }}",
                i_var, m_var,
                pl_var,
                i_var, pos_var, m_var,
                pos_var, sl_var, done_var,
                b_var, s_var, pos_var,
                pos_var, b_var, b_var, b_var,
                hit_var, s_var, pos_var, sl_var, p_var,
                rel_var, hit_var,
                i_var, pos_var, rel_var, m_var, s_var, i_var, i_var, pl_var, pos_var, i_var, pl_var,
                done_var
            ))
            .unwrap();
            Some(PreparedDriver {
                init_val: IterVal::Pair(Box::new(IterVal::Var(i_var, false)), Box::new(IterVal::Var(m_var, false))),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("!{}", done_var)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::HashSetIter
        | IterBaseKind::HashMapIter
        | IterBaseKind::HashMapKeys
        | IterBaseKind::HashMapValues
        | IterBaseKind::HashMapIntoKeys
        | IterBaseKind::HashMapIntoValues => {
            let id = *uid;
            *uid += 1;
            let idx_var = format!("__it_hi_{}", id);
            let is_owned = matches!(src.kind, IterBaseKind::HashMapIntoKeys | IterBaseKind::HashMapIntoValues);
            let recv: Vec<PreTok> = if is_owned {
                let ov = format!("__it_ho_{}", id);
                pre.extend(lex_pre_tokens(&format!("let {} = ", ov)).unwrap());
                if super::lower_helpers::is_simple_lvalue_toks(&src.recv_toks) {
                    pre.extend(src.recv_toks.iter().cloned());
                    pre.push(PreTok::punct(";"));
                } else {
                    pre.push(PreTok::synth(PreTokKind::LParen, "("));
                    pre.extend(src.recv_toks.iter().cloned());
                    pre.extend(lex_pre_tokens(");").unwrap());
                }
                vec![PreTok::ident(&ov)]
            } else {
                src.recv_toks.clone()
            };
            let mut src_toks = lex_pre_tokens("(0usize..").unwrap();
            src_toks.extend(recv.iter().cloned());
            src_toks.extend(lex_pre_tokens(".__eris_cap())").unwrap());
            let mut body_head = lex_pre_tokens("if !").unwrap();
            body_head.extend(recv.iter().cloned());
            body_head.extend(lex_pre_tokens(&format!(".__eris_is_occ({}) {{ continue; }} ", idx_var)).unwrap());
            let init_val = match src.kind {
                IterBaseKind::HashSetIter => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                    body_head.extend(recv);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", idx_var)).unwrap());
                    IterVal::Var(init_var, true)
                }
                IterBaseKind::HashMapKeys => {
                    let kv = format!("__it_hkv_{}", id);
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                    body_head.extend(recv);
                    body_head.extend(
                        lex_pre_tokens(&format!(
                            ".__eris_key_opt_at({}).unwrap(); let {} = &{};",
                            idx_var, init_var, kv
                        ))
                        .unwrap(),
                    );
                    IterVal::Var(init_var, true)
                }
                IterBaseKind::HashMapValues => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                    body_head.extend(recv);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
                    IterVal::Var(init_var, true)
                }
                IterBaseKind::HashMapIntoKeys => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                    body_head.extend(recv);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_key_opt_at({}).unwrap();", idx_var)).unwrap());
                    IterVal::Var(init_var, false)
                }
                IterBaseKind::HashMapIntoValues => {
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", init_var)).unwrap());
                    body_head.extend(recv);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_opt_at({}).unwrap();", idx_var)).unwrap());
                    IterVal::Var(init_var, false)
                }
                _ => {
                    let kv = format!("__it_hkv_{}", id);
                    let kr = format!("__it_hk_{}", id);
                    let vr = format!("__it_hv_{}", id);
                    body_head.extend(lex_pre_tokens(&format!("let {} = ", kv)).unwrap());
                    body_head.extend(recv.iter().cloned());
                    body_head.extend(
                        lex_pre_tokens(&format!(
                            ".__eris_key_opt_at({}).unwrap(); let {} = &{}; let {} = ",
                            idx_var, kr, kv, vr
                        ))
                        .unwrap(),
                    );
                    body_head.extend(recv);
                    body_head.extend(lex_pre_tokens(&format!(".__eris_val_ref_at({});", idx_var)).unwrap());
                    IterVal::Pair(Box::new(IterVal::Var(kr, true)), Box::new(IterVal::Var(vr, true)))
                }
            };
            Some(PreparedDriver {
                init_val,
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: src_toks,
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::HashSetIntersection | IterBaseKind::HashSetDifference => {
            let is_inter = src.kind == IterBaseKind::HashSetIntersection;
            let id = *uid;
            *uid += 1;
            let idx_var = format!("__it_hsi_{}", id);
            let oth_var = format!("__it_hso_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", oth_var)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(");").unwrap());
            let mut src_toks = lex_pre_tokens("(0usize..").unwrap();
            src_toks.extend(src.recv_toks.iter().cloned());
            src_toks.extend(lex_pre_tokens(".__eris_cap())").unwrap());
            let mut body_head = lex_pre_tokens("if !").unwrap();
            body_head.extend(src.recv_toks.iter().cloned());
            body_head.extend(
                lex_pre_tokens(&format!(".__eris_is_occ({}) {{ continue; }} let {} = ", idx_var, init_var)).unwrap(),
            );
            body_head.extend(src.recv_toks.iter().cloned());
            let neg = if is_inter { "!" } else { "" };
            body_head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_ref_at({}); if {}{}.contains({}) {{ continue; }}",
                    idx_var, neg, oth_var, init_var
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, true),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: src_toks,
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::HashSetUnion | IterBaseKind::HashSetSymDiff => {
            let is_sym = src.kind == IterBaseKind::HashSetSymDiff;
            let id = *uid;
            *uid += 1;
            let oth_var = format!("__it_hso_{}", id);
            let lbl = match user_label {
                Some(l) => l.to_string(),
                None => format!("'__it_hs_{}", id),
            };
            pre.extend(lex_pre_tokens(&format!("let {} = (", oth_var)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(");").unwrap());

            let i1 = format!("__it_hsa_{}", id);
            let mut sf1 = lex_pre_tokens(&format!("{} in (0usize..", i1)).unwrap();
            sf1.extend(src.recv_toks.iter().cloned());
            sf1.extend(lex_pre_tokens(".__eris_cap())").unwrap());
            let mut h1 = lex_pre_tokens("if !").unwrap();
            h1.extend(src.recv_toks.iter().cloned());
            h1.extend(lex_pre_tokens(&format!(".__eris_is_occ({}) {{ continue; }} let {} = ", i1, init_var)).unwrap());
            h1.extend(src.recv_toks.iter().cloned());
            h1.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", i1)).unwrap());
            if is_sym {
                h1.extend(lex_pre_tokens(&format!(" if {}.contains({}) {{ continue; }}", oth_var, init_var)).unwrap());
            }

            let i2 = format!("__it_hsb_{}", id);
            let sf2 = lex_pre_tokens(&format!("{} in (0usize..{}.__eris_cap())", i2, oth_var)).unwrap();
            let mut h2 = lex_pre_tokens(&format!(
                "if !{}.__eris_is_occ({}) {{ continue; }} let {} = {}.__eris_ref_at({}); if ",
                oth_var, i2, init_var, oth_var, i2
            ))
            .unwrap();
            h2.extend(src.recv_toks.iter().cloned());
            h2.extend(lex_pre_tokens(&format!(".contains({}) {{ continue; }}", init_var)).unwrap());

            Some(PreparedDriver {
                init_val: IterVal::Var(init_var.clone(), true),
                break_lbl: Some(lbl.clone()),
                loop_kind: PreparedLoopKind::ChainFor { init_var, sources: vec![(sf1, h1), (sf2, h2)], lbl },
            })
        }
        IterBaseKind::BTreeSetIntersection | IterBaseKind::BTreeSetDifference => {
            let is_inter = src.kind == IterBaseKind::BTreeSetIntersection;
            let id = *uid;
            *uid += 1;
            let idx_var = format!("__it_bsi_{}", id);
            let oth_var = format!("__it_bso_{}", id);
            pre.extend(lex_pre_tokens(&format!("let {} = (", oth_var)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(");").unwrap());
            let mut src_toks = lex_pre_tokens("(0usize..").unwrap();
            src_toks.extend(src.recv_toks.iter().cloned());
            src_toks.extend(lex_pre_tokens(".len())").unwrap());
            let mut body_head = lex_pre_tokens(&format!("let {} = ", init_var)).unwrap();
            body_head.extend(src.recv_toks.iter().cloned());
            let neg = if is_inter { "!" } else { "" };
            body_head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_ref_at({}); if {}{}.contains({}) {{ continue; }}",
                    idx_var, neg, oth_var, init_var
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, true),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::SingleFor {
                    init_var: idx_var,
                    source_toks: src_toks,
                    body_head,
                    outer_lbl,
                },
            })
        }
        IterBaseKind::BTreeSetUnion | IterBaseKind::BTreeSetSymDiff => {
            let is_sym = src.kind == IterBaseKind::BTreeSetSymDiff;
            let id = *uid;
            *uid += 1;
            let (oth_var, la_var, lb_var, i_var, j_var, cmp_var) = (
                format!("__it_bso_{}", id),
                format!("__it_bsla_{}", id),
                format!("__it_bslb_{}", id),
                format!("__it_bsa_{}", id),
                format!("__it_bsb_{}", id),
                format!("__it_bsc_{}", id),
            );
            pre.extend(lex_pre_tokens(&format!("let {} = (", oth_var)).unwrap());
            pre.extend_from_slice(src.extra_arg.as_deref().unwrap_or(&[]));
            pre.extend(lex_pre_tokens(&format!("); let {}: usize = ", la_var)).unwrap());
            pre.extend(src.recv_toks.iter().cloned());
            pre.extend(
                lex_pre_tokens(&format!(
                    ".len(); let {}: usize = {}.len(); let mut {}: usize = 0usize; let mut {}: usize = 0usize;",
                    lb_var, oth_var, i_var, j_var
                ))
                .unwrap(),
            );
            let mut body_head = lex_pre_tokens(&format!(
                "let {}: i64 = if {} < {} && {} < {} {{ ",
                cmp_var, i_var, la_var, j_var, lb_var
            ))
            .unwrap();
            body_head.extend(src.recv_toks.iter().cloned());
            body_head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_cmp_at({}, {}.__eris_ref_at({})) }} else if {} < {} {{ -1i64 }} else {{ 1i64 }}; ",
                    i_var, oth_var, j_var, i_var, la_var
                ))
                .unwrap(),
            );
            if is_sym {
                body_head.extend(
                    lex_pre_tokens(&format!(
                        "if {} == 0i64 {{ {} += 1usize; {} += 1usize; continue; }} ",
                        cmp_var, i_var, j_var
                    ))
                    .unwrap(),
                );
            }
            let r_var = format!("__it_bsr_{}", id);
            body_head.extend(
                lex_pre_tokens(&format!("let {} = if {} < 0i64 {{ let {} = ", init_var, cmp_var, r_var)).unwrap(),
            );
            body_head.extend(src.recv_toks.iter().cloned());
            body_head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_ref_at({}); {} += 1usize; {} }} else if {} == 0i64 {{ let {} = ",
                    i_var, i_var, r_var, cmp_var, r_var
                ))
                .unwrap(),
            );
            body_head.extend(src.recv_toks.iter().cloned());
            body_head.extend(
                lex_pre_tokens(&format!(
                    ".__eris_ref_at({}); {} += 1usize; {} += 1usize; {} }} else {{ let {} = {}.__eris_ref_at({}); {} += 1usize; {} }};",
                    i_var, i_var, j_var, r_var, r_var, oth_var, j_var, j_var, r_var
                ))
                .unwrap(),
            );
            Some(PreparedDriver {
                init_val: IterVal::Var(init_var, true),
                break_lbl: outer_lbl.clone(),
                loop_kind: PreparedLoopKind::ZipCharWhile {
                    cond: lex_pre_tokens(&format!("{} < {} || {} < {}", i_var, la_var, j_var, lb_var)).unwrap(),
                    body_head,
                    outer_lbl,
                },
            })
        }
        _ => None,
    }
}

/// Lower `HashMap::retain`, `BTreeMap::retain`, `HashSet::retain`, and `BTreeSet::retain`.
pub(super) fn try_desugar_collection_retain(
    recv: &[PreTok],
    cl: &IterClosure,
    uid: &mut usize,
    col_kinds: &HashMap<String, &'static str>,
) -> Option<Vec<PreTok>> {
    let ck = if recv.len() == 1 && recv[0].kind == PreTokKind::Ident {
        col_kinds.get(&recv[0].text).copied()?
    } else {
        return None;
    };
    let id = *uid;
    *uid += 1;
    let mut out = Vec::new();
    match ck {
        "HashMap" if cl.params.len() == 2 => {
            let (cap_v, sl_v, kv, kr, vr, keep_v) = (
                format!("__ret_cap_{}", id),
                format!("__ret_sl_{}", id),
                format!("__ret_kv_{}", id),
                format!("__ret_kr_{}", id),
                format!("__ret_vr_{}", id),
                format!("__ret_kp_{}", id),
            );
            out.extend(lex_pre_tokens(&format!("{{ let {}: usize = ", cap_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_cap(); for {} in 0usize..{} {{ if ", sl_v, cap_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_is_occ({}) {{ let {} = ", sl_v, kv)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(
                    ".__eris_key_opt_at({}).unwrap(); let {}: bool = {{ let {} = &{}; let {} = ",
                    sl_v, keep_v, kr, kv, vr
                ))
                .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_val_mut_at({});", sl_v)).unwrap());
            emit_iter_val_bind(&cl.params[0], &IterVal::Var(kr, true), false, &mut out);
            emit_iter_val_bind(&cl.params[1], &IterVal::Var(vr, true), false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if !{} {{ ", keep_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_tombstone({}); }} }} }} }}", sl_v)).unwrap());
            Some(out)
        }
        "BTreeMap" if cl.params.len() == 2 => {
            let (len_v, w_v, r_v, kv, kr, vr, keep_v) = (
                format!("__ret_len_{}", id),
                format!("__ret_w_{}", id),
                format!("__ret_r_{}", id),
                format!("__ret_kv_{}", id),
                format!("__ret_kr_{}", id),
                format!("__ret_vr_{}", id),
                format!("__ret_kp_{}", id),
            );
            out.extend(lex_pre_tokens(&format!("{{ let {}: usize = ", len_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(
                    ".len(); let mut {}: usize = 0usize; for {} in 0usize..{} {{ let {} = ",
                    w_v, r_v, len_v, kv
                ))
                .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(
                    ".__eris_key_opt_at({}).unwrap(); let {}: bool = {{ let {} = &{}; let {} = ",
                    r_v, keep_v, kr, kv, vr
                ))
                .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_val_mut_at({});", r_v)).unwrap());
            emit_iter_val_bind(&cl.params[0], &IterVal::Var(kr, true), false, &mut out);
            emit_iter_val_bind(&cl.params[1], &IterVal::Var(vr, true), false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", keep_v, w_v, r_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(".__eris_compact_slot({}, {}); }} {} += 1usize; }} }} ", w_v, r_v, w_v))
                    .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_set_len({}); }}", w_v)).unwrap());
            Some(out)
        }
        "HashSet" if cl.params.len() == 1 => {
            let (cap_v, sl_v, kr, keep_v) = (
                format!("__ret_cap_{}", id),
                format!("__ret_sl_{}", id),
                format!("__ret_kr_{}", id),
                format!("__ret_kp_{}", id),
            );
            out.extend(lex_pre_tokens(&format!("{{ let {}: usize = ", cap_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_cap(); for {} in 0usize..{} {{ if ", sl_v, cap_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(".__eris_is_occ({}) {{ let {}: bool = {{ let {} = ", sl_v, keep_v, kr))
                    .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", sl_v)).unwrap());
            emit_iter_val_bind(&cl.params[0], &IterVal::Var(kr, true), false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if !{} {{ ", keep_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_tombstone({}); }} }} }} }}", sl_v)).unwrap());
            Some(out)
        }
        "BTreeSet" if cl.params.len() == 1 => {
            let (len_v, w_v, r_v, kr, keep_v) = (
                format!("__ret_len_{}", id),
                format!("__ret_w_{}", id),
                format!("__ret_r_{}", id),
                format!("__ret_kr_{}", id),
                format!("__ret_kp_{}", id),
            );
            out.extend(lex_pre_tokens(&format!("{{ let {}: usize = ", len_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(
                    ".len(); let mut {}: usize = 0usize; for {} in 0usize..{} {{ let {}: bool = {{ let {} = ",
                    w_v, r_v, len_v, keep_v, kr
                ))
                .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_ref_at({});", r_v)).unwrap());
            emit_iter_val_bind(&cl.params[0], &IterVal::Var(kr, true), false, &mut out);
            emit_closure_eval_block(&cl.body, &mut out);
            out.extend(lex_pre_tokens(&format!("}}; if {} {{ if {} != {} {{ ", keep_v, w_v, r_v)).unwrap());
            out.extend_from_slice(recv);
            out.extend(
                lex_pre_tokens(&format!(".__eris_compact_slot({}, {}); }} {} += 1usize; }} }} ", w_v, r_v, w_v))
                    .unwrap(),
            );
            out.extend_from_slice(recv);
            out.extend(lex_pre_tokens(&format!(".__eris_set_len({}); }}", w_v)).unwrap());
            Some(out)
        }
        "VecDeque" if cl.params.len() == 1 => Some(super::gen_iter::desugar_vecdeque_retain(recv, cl, id)),
        _ => None,
    }
}

fn extract_named_generic_args(ty: &[PreTok], name: &str) -> Option<Vec<Vec<PreTok>>> {
    if ty.len() >= 4 && ty[0].is_ident(name) && ty[1].is_punct("<") && ty[ty.len() - 1].is_punct(">") {
        let inner = &ty[2..ty.len() - 1];
        Some(split_top_level_commas(inner))
    } else {
        None
    }
}

/// Emit `.collect()` into `String`, `HashSet<T>`, `BTreeSet<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`, or `Vec<T>`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_collect_consumer(
    tf: Option<&[PreTok]>,
    hint_ty: Option<&[PreTok]>,
    driver: &IterDriver,
    was_mapped: bool,
    cur_val: &IterVal,
    cur_is_ref: bool,
    uid: &mut usize,
    pre: &mut Vec<PreTok>,
    loop_body: &mut Vec<PreTok>,
    post: &mut Vec<PreTok>,
) {
    let id = *uid;
    *uid += 1;
    let out_v = format!("__it_col_{}", id);
    let target = tf.or(hint_ty);
    if target.is_some_and(|t| t.len() == 1 && t[0].is_ident("String")) {
        pre.extend(lex_pre_tokens(&format!("let mut {} = String::new();", out_v)).unwrap());
        let is_str_elem = !was_mapped
            && matches!(
                driver.base_kind(),
                IterBaseKind::Lines
                    | IterBaseKind::SplitWhitespace
                    | IterBaseKind::Split
                    | IterBaseKind::RSplit
                    | IterBaseKind::SplitN
                    | IterBaseKind::RSplitN
                    | IterBaseKind::SplitTerminator
                    | IterBaseKind::RSplitTerminator
                    | IterBaseKind::StrSplitInclusive
                    | IterBaseKind::SplitAsciiWhitespace
            );
        let cv_name = cur_val.var_name().unwrap_or("__it_0");
        if is_str_elem {
            loop_body.extend(lex_pre_tokens(&format!("{}.push_str({});", out_v, cv_name)).unwrap());
        } else {
            loop_body.extend(lex_pre_tokens(&format!("{}.push({});", out_v, cv_name)).unwrap());
        }
        post.push(PreTok::ident(&out_v));
        return;
    }
    for (col_name, add_method) in
        [("HashSet", "insert"), ("BTreeSet", "insert"), ("VecDeque", "push_back"), ("BinaryHeap", "push")]
    {
        if let Some(args) = target.and_then(|t| extract_named_generic_args(t, col_name))
            && args.len() == 1
        {
            let elem_ty = if args[0].len() == 1 && args[0][0].is_ident("_") {
                cur_val.default_ty_toks(driver, was_mapped)
            } else {
                args[0].clone()
            };
            let elem_is_ref = elem_ty.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = {}::<", out_v, col_name)).unwrap());
            pre.extend(elem_ty);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            loop_body.extend(lex_pre_tokens(&format!("{}.{}(", out_v, add_method)).unwrap());
            if cur_is_ref && !elem_is_ref {
                loop_body.push(PreTok::punct("*"));
            }
            loop_body.extend(cur_val.materialize_expr());
            loop_body.extend(lex_pre_tokens(");").unwrap());
            post.push(PreTok::ident(&out_v));
            return;
        }
    }
    for map_name in ["HashMap", "BTreeMap"] {
        if let Some(args) = target.and_then(|t| extract_named_generic_args(t, map_name))
            && args.len() == 2
        {
            let resolve_side = |arg: &[PreTok], side_val: Option<&IterVal>| -> Vec<PreTok> {
                if arg.len() == 1 && arg[0].is_ident("_") {
                    side_val
                        .map(|sv| sv.default_ty_toks(driver, was_mapped))
                        .unwrap_or_else(|| vec![PreTok::ident("i64")])
                } else {
                    arg.to_vec()
                }
            };
            let (kt, vt) = if let IterVal::Pair(lhs, rhs) = cur_val {
                (resolve_side(&args[0], Some(lhs)), resolve_side(&args[1], Some(rhs)))
            } else {
                (resolve_side(&args[0], None), resolve_side(&args[1], None))
            };
            let k_is_ref = kt.first().is_some_and(|t| t.is_punct("&"));
            let v_is_ref = vt.first().is_some_and(|t| t.is_punct("&"));
            pre.extend(lex_pre_tokens(&format!("let mut {} = {}::<", out_v, map_name)).unwrap());
            pre.extend(kt);
            pre.push(PreTok::punct(","));
            pre.extend(vt);
            pre.extend(lex_pre_tokens(">::new();").unwrap());
            if let IterVal::Pair(lhs, rhs) = cur_val {
                loop_body.extend(lex_pre_tokens(&format!("{}.insert(", out_v)).unwrap());
                if lhs.is_ref() && !k_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(lhs.materialize_expr());
                loop_body.push(PreTok::punct(","));
                if rhs.is_ref() && !v_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(rhs.materialize_expr());
                loop_body.extend(lex_pre_tokens(");").unwrap());
            } else {
                let (ka, va) = (format!("__it_mk_{}", id), format!("__it_mv_{}", id));
                loop_body.extend(lex_pre_tokens(&format!("let ({}, {}) = ", ka, va)).unwrap());
                if cur_is_ref {
                    loop_body.push(PreTok::punct("*"));
                }
                loop_body.extend(cur_val.materialize_expr());
                loop_body.extend(lex_pre_tokens(&format!("; {}.insert({}, {});", out_v, ka, va)).unwrap());
            }
            post.push(PreTok::ident(&out_v));
            return;
        }
    }
    let elem_ty = target.and_then(extract_vec_inner_ty).unwrap_or_else(|| cur_val.default_ty_toks(driver, was_mapped));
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
    post.push(PreTok::ident(&out_v));
}
