//! Reference CPU monomorphizer (1:1 mirror of `src/shaders/generics/*.metal`).

use std::collections::HashMap;

use super::{
    GEN_KIND_ENUM, GEN_KIND_FN, GEN_KIND_IMPL, GEN_KIND_STRUCT, GenericDef, InstantiationRecord, MAX_MONO_ITERATIONS,
    MONO_ACT_DROP, MONO_ACT_KEEP, MONO_ACT_RENAME, MONO_ACT_SPLIT_SHR, MONO_INVALID_U32, MONO_MAX_TPARAMS,
    build_mangled_names, compute_dedup_key, mangle_hash,
};
use crate::bytecode::*;

/// CPU mirror of `mono_def_skip_layout` for differential testing and unit verification.
pub(super) fn cpu_def_skip_layout(d: &GenericDef) -> (u32, u32, u32, u32, u32, u32, u32) {
    let raw_len = d.end_tok.saturating_sub(d.start_tok);
    let mut skip0 = 0u32;
    let mut skip1 = 0u32;
    let mut skip2 = 0u32;

    let mut s0_beg = raw_len;
    if d.lt_tok != MONO_INVALID_U32
        && d.gt_tok != MONO_INVALID_U32
        && d.lt_tok >= d.start_tok
        && d.gt_tok >= d.lt_tok
        && d.gt_tok < d.end_tok
    {
        s0_beg = d.lt_tok - d.start_tok;
        skip0 = d.gt_tok - d.lt_tok + 1;
    }
    let s0_end = s0_beg + skip0;

    let mut s1_beg = s0_end;
    if d.owner_lt_tok != MONO_INVALID_U32
        && d.owner_gt_tok != MONO_INVALID_U32
        && d.owner_lt_tok >= d.start_tok
        && d.owner_gt_tok >= d.owner_lt_tok
        && d.owner_gt_tok < d.end_tok
    {
        let cand_beg = d.owner_lt_tok - d.start_tok;
        if cand_beg >= s0_end {
            s1_beg = cand_beg;
            skip1 = d.owner_gt_tok - d.owner_lt_tok + 1;
        }
    }
    let s1_end = s1_beg + skip1;

    let mut s2_beg = raw_len;
    if d.where_start != MONO_INVALID_U32
        && d.where_end != MONO_INVALID_U32
        && d.where_start >= d.start_tok
        && d.where_end > d.where_start
        && d.where_end <= d.end_tok
    {
        let cand_beg = d.where_start - d.start_tok;
        if cand_beg >= s1_end {
            s2_beg = cand_beg;
            skip2 = d.where_end - d.where_start;
        }
    }

    (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2)
}

#[derive(Debug, Clone)]
pub struct CpuMonoResult {
    pub tokens: Vec<Token>,
    pub tok_hi32: Vec<u32>,
    pub num_generic_defs: usize,
    pub num_instantiations: usize,
    pub iterations: usize,
    pub mangled_names: HashMap<u32, String>,
}

/// Exact CPU reference simulator of every GPU pass in `src/shaders/generics.metal`.
pub fn cpu_reference_monomorphize(
    src: &[u8],
    orig_tokens: &[Token],
    orig_tok_hi32: &[u32],
    brace_depth: &[u32],
) -> Result<CpuMonoResult, String> {
    let n = orig_tokens.len();
    if n == 0 {
        return Ok(CpuMonoResult {
            tokens: Vec::new(),
            tok_hi32: Vec::new(),
            num_generic_defs: 0,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    // Pass M1A: mono_mark_generics
    let mut gen_kw_toks = Vec::new();
    for i in 0..n {
        if brace_depth[i] == 0 {
            let k = orig_tokens[i].kind;
            if (k == TOK_KW_FN || k == TOK_KW_STRUCT || k == TOK_KW_ENUM)
                && i + 2 < n
                && orig_tokens[i + 1].kind == TOK_IDENT
                && orig_tokens[i + 2].kind == TOK_LT
            {
                gen_kw_toks.push(i as u32);
            } else if k == TOK_KW_IMPL && i + 1 < n && orig_tokens[i + 1].kind == TOK_LT {
                gen_kw_toks.push(i as u32);
            }
        }
    }

    let num_generic_defs = gen_kw_toks.len();
    if num_generic_defs == 0 {
        return Ok(CpuMonoResult {
            tokens: orig_tokens.to_vec(),
            tok_hi32: orig_tok_hi32.to_vec(),
            num_generic_defs: 0,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    // Pass M1C: mono_extract_generic_defs
    let mut generic_defs = Vec::with_capacity(num_generic_defs);
    let mut gen_sym: HashMap<u32, usize> = HashMap::new();
    let mut num_impl_defs = 0usize;

    for (gid, &kw_tok) in gen_kw_toks.iter().enumerate() {
        let kw = kw_tok as usize;
        let kw_kind = orig_tokens[kw].kind;
        let start_tok = if kw > 0 && orig_tokens[kw - 1].kind == TOK_KW_PUB && brace_depth[kw - 1] == 0 {
            (kw - 1) as u32
        } else {
            kw_tok
        };
        let def_kind = match kw_kind {
            TOK_KW_STRUCT => GEN_KIND_STRUCT,
            TOK_KW_ENUM => GEN_KIND_ENUM,
            TOK_KW_IMPL => GEN_KIND_IMPL,
            _ => GEN_KIND_FN,
        };
        let (mut name_tok, lt_tok) =
            if def_kind == GEN_KIND_IMPL { (kw_tok, kw_tok + 1) } else { (kw_tok + 1, kw_tok + 2) };

        let mut gt_tok = MONO_INVALID_U32;
        let mut param_count = 0usize;
        let mut param_hashes = [0u32; 4];
        let mut angle_depth = 1u32;
        let mut expect_param = true;
        let mut too_many = false;

        for p in (lt_tok as usize + 1)..n {
            let tk = orig_tokens[p].kind;
            if tk == TOK_LT {
                angle_depth += 1;
                expect_param = false;
            } else if tk == TOK_GT {
                angle_depth -= 1;
                if angle_depth == 0 {
                    gt_tok = p as u32;
                    break;
                }
            } else if tk == TOK_SHR {
                if angle_depth <= 2 {
                    gt_tok = p as u32;
                    break;
                }
                angle_depth -= 2;
            } else if angle_depth == 1 {
                if tk == TOK_COMMA {
                    expect_param = true;
                } else if tk == TOK_APOSTROPHE {
                    expect_param = false;
                } else if tk == TOK_IDENT && expect_param {
                    if param_count < MONO_MAX_TPARAMS {
                        param_hashes[param_count] = orig_tokens[p].data;
                        param_count += 1;
                    } else {
                        too_many = true;
                    }
                    expect_param = false;
                } else {
                    expect_param = false;
                }
            }
        }

        if gt_tok == MONO_INVALID_U32 || param_count == 0 || too_many {
            return Err("CPU ref: invalid generic definition".to_string());
        }

        let mut owner_lt_tok = MONO_INVALID_U32;
        let mut owner_gt_tok = MONO_INVALID_U32;
        let mut scan_start = gt_tok as usize + 1;

        if def_kind == GEN_KIND_IMPL {
            if scan_start < n && orig_tokens[scan_start].kind == TOK_IDENT {
                let mut p = scan_start + 1;
                if p < n && orig_tokens[p].kind == TOK_LT {
                    let mut td = 1u32;
                    for q in (p + 1)..n {
                        let tk = orig_tokens[q].kind;
                        if tk == TOK_LT {
                            td += 1;
                        } else if tk == TOK_GT {
                            td -= 1;
                            if td == 0 {
                                p = q + 1;
                                break;
                            }
                        } else if tk == TOK_SHR {
                            if td <= 2 {
                                p = q + 1;
                                break;
                            }
                            td -= 2;
                        }
                    }
                }
                if p < n && orig_tokens[p].kind == TOK_KW_FOR {
                    scan_start = p + 1;
                }
            }
            if scan_start < n && orig_tokens[scan_start].kind == TOK_IDENT {
                name_tok = scan_start as u32;
                scan_start += 1;
                if scan_start < n && orig_tokens[scan_start].kind == TOK_LT {
                    owner_lt_tok = scan_start as u32;
                    let mut od = 1u32;
                    for p in (owner_lt_tok as usize + 1)..n {
                        let tk = orig_tokens[p].kind;
                        if tk == TOK_LT {
                            od += 1;
                        } else if tk == TOK_GT {
                            od -= 1;
                            if od == 0 {
                                owner_gt_tok = p as u32;
                                scan_start = p + 1;
                                break;
                            }
                        } else if tk == TOK_SHR {
                            if od <= 2 {
                                owner_gt_tok = p as u32;
                                scan_start = p + 1;
                                break;
                            }
                            od -= 2;
                        }
                    }
                }
            }
        }

        let name_hash = if (name_tok as usize) < n && orig_tokens[name_tok as usize].kind == TOK_IDENT {
            orig_tokens[name_tok as usize].data
        } else {
            0
        };

        let mut where_start = MONO_INVALID_U32;
        let mut where_end = MONO_INVALID_U32;
        let mut body_tok = MONO_INVALID_U32;
        let mut end_tok = n as u32;
        let mut ended_with_semi = false;
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;

        for p in scan_start..n {
            if brace_depth[p] != 0 {
                continue;
            }
            let tk = orig_tokens[p].kind;
            if tk == TOK_LPAREN {
                paren_depth += 1;
                continue;
            } else if tk == TOK_RPAREN {
                paren_depth = paren_depth.saturating_sub(1);
                continue;
            } else if tk == TOK_LBRACKET {
                bracket_depth += 1;
                continue;
            } else if tk == TOK_RBRACKET {
                bracket_depth = bracket_depth.saturating_sub(1);
                continue;
            }
            if paren_depth != 0 || bracket_depth != 0 {
                continue;
            }
            if tk == TOK_KW_WHERE && where_start == MONO_INVALID_U32 {
                where_start = p as u32;
            } else if tk == TOK_LBRACE {
                body_tok = p as u32;
                if where_start != MONO_INVALID_U32 {
                    where_end = p as u32;
                }
                break;
            } else if tk == TOK_SEMI && def_kind == GEN_KIND_STRUCT {
                if where_start != MONO_INVALID_U32 {
                    where_end = p as u32;
                }
                end_tok = (p + 1) as u32;
                ended_with_semi = true;
                break;
            }
        }

        if !ended_with_semi && body_tok != MONO_INVALID_U32 {
            for q in (body_tok as usize + 1)..n {
                if orig_tokens[q].kind == TOK_RBRACE && brace_depth[q] == 1 {
                    end_tok = (q + 1) as u32;
                    break;
                }
            }
        }

        generic_defs.push(GenericDef {
            start_tok,
            end_tok,
            name_tok,
            name_hash,
            lt_tok,
            gt_tok,
            where_start,
            where_end,
            def_kind,
            param_count: param_count as u32,
            owner_lt_tok,
            owner_gt_tok,
            param_hashes,
        });

        if def_kind == GEN_KIND_IMPL {
            num_impl_defs += 1;
        } else if name_hash != 0 {
            gen_sym.entry(name_hash).or_insert(gid);
        }
    }

    // Pass M1D..M1F: Difference-array template masking + initial compaction.
    let mut diff = vec![0u32; n];
    for d in &generic_defs {
        if d.start_tok < d.end_tok && (d.start_tok as usize) < n {
            diff[d.start_tok as usize] = diff[d.start_tok as usize].wrapping_add(1);
            if (d.end_tok as usize) < n {
                diff[d.end_tok as usize] = diff[d.end_tok as usize].wrapping_sub(1);
            }
        }
    }
    let mut cur_tokens = Vec::new();
    let mut cur_hi32 = Vec::new();
    let mut excl = 0u32;
    for i in 0..n {
        let incl = excl.wrapping_add(diff[i]);
        excl = incl;
        if incl == 0 {
            cur_tokens.push(orig_tokens[i]);
            cur_hi32.push(orig_tok_hi32[i]);
        }
    }

    if cur_tokens.is_empty() {
        return Ok(CpuMonoResult {
            tokens: Vec::new(),
            tok_hi32: Vec::new(),
            num_generic_defs,
            num_instantiations: 0,
            iterations: 0,
            mangled_names: HashMap::new(),
        });
    }

    let mut inst_ht: HashMap<u32, usize> = HashMap::new();
    let mut insts: Vec<InstantiationRecord> = Vec::new();
    let mut prev_insts = 0usize;
    let mut iterations = 0usize;

    let mut converged = false;
    for iter in 1..=(MAX_MONO_ITERATIONS + 1) {
        let clen = cur_tokens.len();
        let mut actions = vec![MONO_ACT_KEEP; clen];
        let mut new_hashes = vec![0u32; clen];
        let mut sites_rewritten = 0usize;

        // Pass M2: mono_discover_and_mark_sites
        for i in 0..clen {
            let tok = cur_tokens[i];
            if tok.kind != TOK_IDENT {
                continue;
            }
            let Some(&gen_id) = gen_sym.get(&tok.data) else {
                continue;
            };
            let def = generic_defs[gen_id];
            if def.param_count == 0 || (def.param_count as usize) > MONO_MAX_TPARAMS {
                continue;
            }

            let mut p = i + 1;
            if p + 1 < clen && cur_tokens[p].kind == TOK_COLON_COLON && cur_tokens[p + 1].kind == TOK_LT {
                p = i + 3;
            } else if def.def_kind != GEN_KIND_FN && p < clen && cur_tokens[p].kind == TOK_LT {
                p = i + 2;
            } else {
                continue;
            }

            let mut arg_hashes = [0u32; 4];
            let mut arg_offsets = [0u32; 4];
            let mut arg_lens = [0u32; 4];
            let mut parsed = 0usize;
            let mut close_tok = MONO_INVALID_U32;
            let mut close_is_shr = false;

            for _ in 0..MONO_MAX_TPARAMS {
                if p >= clen {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                let atok = cur_tokens[p];
                if atok.kind != TOK_IDENT {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                arg_hashes[parsed] = atok.data;
                arg_offsets[parsed] = atok.offset;
                arg_lens[parsed] = atok.len;
                parsed += 1;
                p += 1;
                if p >= clen {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
                let sep = cur_tokens[p].kind;
                if sep == TOK_COMMA {
                    p += 1;
                    if p < clen && (cur_tokens[p].kind == TOK_GT || cur_tokens[p].kind == TOK_SHR) {
                        close_tok = p as u32;
                        close_is_shr = cur_tokens[p].kind == TOK_SHR;
                        break;
                    }
                    if parsed >= def.param_count as usize {
                        close_tok = MONO_INVALID_U32;
                        break;
                    }
                } else if sep == TOK_GT {
                    close_tok = p as u32;
                    close_is_shr = false;
                    break;
                } else if sep == TOK_SHR {
                    close_tok = p as u32;
                    close_is_shr = true;
                    break;
                } else {
                    close_tok = MONO_INVALID_U32;
                    break;
                }
            }

            if close_tok == MONO_INVALID_U32 || parsed != def.param_count as usize {
                continue;
            }

            let mangled = mangle_hash(def.name_hash, &arg_hashes[..parsed]);
            let dedup_key = compute_dedup_key(mangled, gen_id as u32, false);
            inst_ht.entry(dedup_key).or_insert_with(|| {
                let id = insts.len();
                insts.push(InstantiationRecord {
                    generic_id: gen_id as u32,
                    mangled_hash: mangled,
                    arg_count: parsed as u32,
                    iter_discovered: iter as u32,
                    arg_hashes,
                    arg_tok_offsets: arg_offsets,
                    arg_tok_lens: arg_lens,
                });
                id
            });

            actions[i] = MONO_ACT_RENAME;
            new_hashes[i] = mangled;
            let drop_end = if close_is_shr { close_tok as usize } else { close_tok as usize + 1 };
            for act in &mut actions[(i + 1)..drop_end] {
                *act = MONO_ACT_DROP;
            }
            if close_is_shr {
                actions[close_tok as usize] = MONO_ACT_SPLIT_SHR;
            }
            sites_rewritten += 1;
        }

        // Pass M2B: enqueue impls
        if num_impl_defs > 0 && insts.len() > prev_insts {
            let snap_end = insts.len();
            for inst_idx in prev_insts..snap_end {
                let rec = insts[inst_idx];
                let def = generic_defs[rec.generic_id as usize];
                if def.def_kind != GEN_KIND_STRUCT && def.def_kind != GEN_KIND_ENUM {
                    continue;
                }
                for (g, cand) in generic_defs.iter().enumerate() {
                    if cand.def_kind == GEN_KIND_IMPL
                        && cand.name_hash == def.name_hash
                        && cand.param_count == rec.arg_count
                    {
                        let dedup_key = compute_dedup_key(rec.mangled_hash, g as u32, true);
                        inst_ht.entry(dedup_key).or_insert_with(|| {
                            let id = insts.len();
                            insts.push(InstantiationRecord {
                                generic_id: g as u32,
                                mangled_hash: rec.mangled_hash,
                                arg_count: rec.arg_count,
                                iter_discovered: iter as u32,
                                arg_hashes: rec.arg_hashes,
                                arg_tok_offsets: rec.arg_tok_offsets,
                                arg_tok_lens: rec.arg_tok_lens,
                            });
                            id
                        });
                    }
                }
            }
        }

        let new_insts = insts.len() - prev_insts;
        if sites_rewritten == 0 && new_insts == 0 {
            converged = true;
            break;
        }
        if iter > MAX_MONO_ITERATIONS {
            return Err(format!("CPU ref monomorphizer did not converge within {} iterations", MAX_MONO_ITERATIONS));
        }

        // Pass M3B: compact rewritten tokens
        let mut next_tokens = Vec::new();
        let mut next_hi32 = Vec::new();
        for i in 0..clen {
            let act = actions[i];
            if act == MONO_ACT_DROP {
                continue;
            }
            let mut tok = cur_tokens[i];
            let mut hi32 = cur_hi32[i];
            if act == MONO_ACT_RENAME {
                tok.data = new_hashes[i];
                hi32 = 0;
            } else if act == MONO_ACT_SPLIT_SHR {
                tok.kind = TOK_GT;
                tok.offset += 1;
                tok.len = 1;
                tok.data = 0;
                hi32 = 0;
            }
            next_tokens.push(tok);
            next_hi32.push(hi32);
        }

        // Pass M4: expand newly discovered instantiations via exact O(1) index mapping
        for inst_idx in prev_insts..insts.len() {
            let rec = insts[inst_idx];
            let d = generic_defs[rec.generic_id as usize];
            let (raw_len, s0_beg, skip0, s1_beg, skip1, s2_beg, skip2) = cpu_def_skip_layout(&d);
            let spec_len = raw_len.saturating_sub(skip0 + skip1 + skip2);

            for out_idx in 0..spec_len {
                let mut rel = out_idx;
                if rel >= s0_beg {
                    rel += skip0;
                }
                if rel >= s1_beg {
                    rel += skip1;
                }
                if rel >= s2_beg {
                    rel += skip2;
                }
                let src_tok = (d.start_tok + rel) as usize;
                let mut tok = orig_tokens[src_tok];
                let mut hi32 = orig_tok_hi32[src_tok];

                if src_tok as u32 == d.name_tok {
                    tok.data = rec.mangled_hash;
                    hi32 = 0;
                } else if tok.kind == TOK_IDENT {
                    let after_dot = src_tok > d.start_tok as usize && orig_tokens[src_tok - 1].kind == TOK_DOT;
                    if !after_dot {
                        for k in 0..(d.param_count as usize) {
                            if tok.data == d.param_hashes[k] {
                                tok.kind = TOK_IDENT;
                                tok.offset = rec.arg_tok_offsets[k];
                                tok.len = rec.arg_tok_lens[k];
                                tok.data = rec.arg_hashes[k];
                                hi32 = 0;
                                break;
                            }
                        }
                    }
                }
                next_tokens.push(tok);
                next_hi32.push(hi32);
            }
        }

        cur_tokens = next_tokens;
        cur_hi32 = next_hi32;
        prev_insts = insts.len();
        iterations = iter;
    }

    if !converged {
        return Err(format!("CPU ref monomorphizer did not converge within {} iterations", MAX_MONO_ITERATIONS));
    }

    let mangled_names = build_mangled_names(src, orig_tokens, &generic_defs, &insts);

    Ok(CpuMonoResult {
        tokens: cur_tokens,
        tok_hi32: cur_hi32,
        num_generic_defs,
        num_instantiations: insts.len(),
        iterations,
        mangled_names,
    })
}
