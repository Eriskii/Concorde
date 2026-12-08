//! Borrow-checker extraction context, hash tables, CFG/loan builders, and type/span scanners (1:1 mirror of `defs.metal` + `parse_helpers.metal`).

use super::*;
use crate::bytecode::*;

pub(super) fn cpu_compute_brace_depth(tokens: &[Token]) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut d: u32 = 0;
    for t in tokens {
        out.push(d);
        if t.kind == TOK_LBRACE {
            d = d.wrapping_add(1);
        } else if t.kind == TOK_RBRACE {
            d = d.wrapping_sub(1);
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
pub(super) struct CpuCtrlFrame {
    pub(super) kind: u32,
    pub(super) pt_a: u32,
    pub(super) pt_b: u32,
    pub(super) assign_target: u32,
    pub(super) assign_flags: u32,
    pub(super) is_tail_ctx: u32,
}

pub(super) struct CpuExtractCtx {
    pub(super) var_hashes: [u32; BCK_MAX_VARS],
    pub(super) var_scopes: [u32; BCK_MAX_VARS],
    pub(super) var_active_mask: u64,
    pub(super) scope_depth: u32,
    pub(super) cur_pt: u32,
    pub(super) ctrl_sp: usize,
    pub(super) ctrl: [CpuCtrlFrame; BCK_MAX_CTRL_DEPTH],
}

impl Default for CpuExtractCtx {
    fn default() -> Self {
        Self {
            var_hashes: [0; BCK_MAX_VARS],
            var_scopes: [0; BCK_MAX_VARS],
            var_active_mask: 0,
            scope_depth: 0,
            cur_pt: BCK_NO_PT,
            ctrl_sp: 0,
            ctrl: [CpuCtrlFrame::default(); BCK_MAX_CTRL_DEPTH],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct CpuCallFrame {
    pub(super) arg_imm_mask: u64,
    pub(super) arg_mut_mask: u64,
    pub(super) arg_use_mask: u64,
    pub(super) arg_move_mask: u64,
    pub(super) paren_depth: u32,
    pub(super) is_borrow_macro: u32,
    pub(super) propagate_ref_target: u32,
}

#[inline]
pub(super) fn cpu_is_self_val(t: Token) -> bool {
    t.kind == TOK_KW_SELF_VAL || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF)
}

#[inline]
pub(super) fn cpu_is_self_ty(t: Token) -> bool {
    t.kind == TOK_KW_SELF_TY || (t.kind == TOK_IDENT && t.data == BCK_HASH_SELF_TY)
}

#[inline]
pub(super) fn cpu_is_primitive_copy_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_I64
            | BCK_HASH_U64
            | BCK_HASH_I32
            | BCK_HASH_U32
            | BCK_HASH_I16
            | BCK_HASH_U16
            | BCK_HASH_I8
            | BCK_HASH_U8
            | BCK_HASH_ISIZE
            | BCK_HASH_USIZE
            | BCK_HASH_F32
            | BCK_HASH_F64
            | BCK_HASH_BOOL
            | BCK_HASH_CHAR
    )
}

#[inline]
pub(super) fn cpu_is_builtin_noncopy_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_VEC
            | BCK_HASH_BOX
            | BCK_HASH_STRING
            | BCK_HASH_HASHMAP
            | BCK_HASH_HASHSET
            | BCK_HASH_BTREEMAP
            | BCK_HASH_BTREESET
    )
}

#[inline]
pub(super) fn cpu_is_mutating_std_method(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_PUSH
            | BCK_HASH_POP
            | BCK_HASH_CLEAR
            | BCK_HASH_INSERT
            | BCK_HASH_REMOVE
            | BCK_HASH_SORT
            | BCK_HASH_EXTEND
            | BCK_HASH_SWAP
            | BCK_HASH_REVERSE
            | BCK_HASH_FILL
            | BCK_HASH_AS_MUT_SLICE
            | BCK_HASH_SPLIT_AT_MUT
            | BCK_HASH_GET_MUT
            | BCK_HASH_EXTEND_FROM_SLICE
            | BCK_HASH_CHUNKS_MUT
            | BCK_HASH_CHUNKS_EXACT_MUT
            | BCK_HASH_ROTATE_LEFT
            | BCK_HASH_ROTATE_RIGHT
            | BCK_HASH_SWAP_REMOVE
            | BCK_HASH_DEDUP
            | BCK_HASH_PUSH_BACK
            | BCK_HASH_PUSH_FRONT
            | BCK_HASH_POP_FRONT
            | BCK_HASH_POP_BACK
            | BCK_HASH_FRONT_MUT
            | BCK_HASH_BACK_MUT
            | BCK_HASH_POP_FIRST
            | BCK_HASH_POP_LAST
            | BCK_HASH_RETAIN
            | BCK_HASH_INSERT_STR
            | BCK_HASH_SPLIT_OFF
            | BCK_HASH_APPEND
            | BCK_HASH_PUSH_STR
            | BCK_HASH_TRUNCATE
            | BCK_HASH_RESERVE
            | BCK_HASH_RESIZE
            | BCK_HASH_ENTRY
            | BCK_HASH_ENTRY_GET_MUT
            | BCK_HASH_ENTRY_INSERT_MUT
    )
}

#[inline]
pub(super) fn cpu_is_borrow_macro_hash(h: u32) -> bool {
    matches!(
        h,
        BCK_HASH_PRINTLN
            | BCK_HASH_EPRINTLN
            | BCK_HASH_PRINT
            | BCK_HASH_EPRINT
            | BCK_HASH_FORMAT
            | BCK_HASH_ASSERT
            | BCK_HASH_ASSERT_EQ
            | BCK_HASH_ASSERT_NE
            | BCK_HASH_DBG
    )
}

#[inline]
pub(super) fn cpu_is_assign_op(k: u32) -> bool {
    (TOK_EQ..=TOK_SHR_EQ).contains(&k)
}

#[inline]
pub(super) fn cpu_is_binary_op(k: u32) -> bool {
    ((TOK_PLUS..=TOK_PIPE_PIPE).contains(&k) && k != TOK_BANG)
        || k == TOK_KW_AS
        || k == TOK_DOT_DOT
        || k == TOK_DOT_DOT_EQ
}

pub(super) fn cpu_hashset_insert(table: &mut [u32], mask: u32, key: u32) {
    if key == 0 {
        return;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        if table[slot] == 0 {
            table[slot] = key;
            return;
        }
        if table[slot] == key {
            return;
        }
        slot = (slot + 1) & (mask as usize);
    }
}

pub(super) fn cpu_hashset_contains(table: &[u32], mask: u32, key: u32) -> bool {
    if key == 0 {
        return false;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        let h = table[slot];
        if h == 0 {
            return false;
        }
        if h == key {
            return true;
        }
        slot = (slot + 1) & (mask as usize);
    }
    false
}

pub(super) fn cpu_hashmap_insert(keys: &mut [u32], vals: &mut [u32], mask: u32, key: u32, val: u32) {
    if key == 0 {
        return;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        if keys[slot] == 0 {
            keys[slot] = key;
            vals[slot] = val;
            return;
        }
        if keys[slot] == key {
            if val > vals[slot] {
                vals[slot] = val;
            }
            return;
        }
        slot = (slot + 1) & (mask as usize);
    }
}

pub(super) fn cpu_hashmap_lookup(keys: &[u32], vals: &[u32], mask: u32, key: u32) -> u32 {
    if key == 0 {
        return 0;
    }
    let mut slot = (key & mask) as usize;
    for _ in 0..=(mask as usize) {
        let h = keys[slot];
        if h == 0 {
            return 0;
        }
        if h == key {
            return vals[slot];
        }
        slot = (slot + 1) & (mask as usize);
    }
    0
}

pub(super) fn cpu_is_noncopy_type_hash(h: u32, nc_hashes: &[u32], nc_mask: u32) -> bool {
    if cpu_is_primitive_copy_hash(h) {
        return false;
    }
    if cpu_is_builtin_noncopy_hash(h) {
        return true;
    }
    cpu_hashset_contains(nc_hashes, nc_mask, h)
}

pub(super) fn cpu_add_edge(facts: &mut BckFnFacts, from_pt: u32, to_pt: u32) {
    if from_pt as usize >= BCK_MAX_POINTS || to_pt as usize >= BCK_MAX_POINTS {
        return;
    }
    if from_pt == BCK_NO_PT || to_pt == BCK_NO_PT {
        return;
    }
    let e = facts.num_edges as usize;
    if e >= BCK_MAX_EDGES {
        return;
    }
    facts.edges[e] = (from_pt << 8) | to_pt;
    facts.num_edges += 1;
}

pub(super) fn cpu_alloc_pt(facts: &mut BckFnFacts, tok_idx: u32) -> u32 {
    let p = facts.num_points as usize;
    if p >= BCK_MAX_POINTS {
        return BCK_NO_PT;
    }
    facts.num_points += 1;
    facts.pt_tok[p] = tok_idx;
    facts.pt_ret_info[p] = BCK_NO_VAR;
    p as u32
}

pub(super) fn cpu_chain_pt(facts: &mut BckFnFacts, ctx: &mut CpuExtractCtx, tok_idx: u32) -> u32 {
    let p = cpu_alloc_pt(facts, tok_idx);
    if p != BCK_NO_PT && ctx.cur_pt != BCK_NO_PT {
        cpu_add_edge(facts, ctx.cur_pt, p);
    }
    ctx.cur_pt = p;
    p
}

pub(super) fn cpu_add_subset(facts: &mut BckFnFacts, from_v: u32, to_v: u32) {
    if from_v as usize >= BCK_MAX_VARS || to_v as usize >= BCK_MAX_VARS || from_v == to_v {
        return;
    }
    let s = facts.num_subsets as usize;
    if s >= BCK_MAX_SUBSETS {
        return;
    }
    let packed = (from_v << 8) | to_v;
    for i in 0..s {
        if facts.subsets[i] == packed {
            return;
        }
    }
    facts.subsets[s] = packed;
    facts.num_subsets += 1;
}

pub(super) fn cpu_alloc_loan(facts: &mut BckFnFacts, var_id: u32, is_mut: bool, is_local: bool, tok_idx: u32) -> u32 {
    let l = facts.num_loans as usize;
    if l >= BCK_MAX_LOANS {
        return BCK_INVALID_U32;
    }
    facts.num_loans += 1;
    facts.loan_var[l] = var_id;
    facts.loan_tok[l] = tok_idx;
    if is_mut {
        facts.loan_mut_mask |= 1u32 << l;
    }
    if is_local {
        facts.loan_local_mask |= 1u32 << l;
    }
    l as u32
}

pub(super) fn cpu_lookup_var(ctx: &CpuExtractCtx, num_vars: u32, name_hash: u32) -> u32 {
    let mut found = BCK_NO_VAR;
    for i in 0..(num_vars as usize) {
        if ((ctx.var_active_mask & (1u64 << i)) != 0) && ctx.var_hashes[i] == name_hash {
            found = i as u32;
        }
    }
    found
}

pub(super) fn cpu_declare_var(facts: &mut BckFnFacts, ctx: &mut CpuExtractCtx, name_hash: u32) -> u32 {
    let v = if (facts.num_vars as usize) < BCK_MAX_VARS {
        let idx = facts.num_vars;
        facts.num_vars += 1;
        idx
    } else {
        let existing = cpu_lookup_var(ctx, BCK_MAX_VARS as u32, name_hash);
        if existing == BCK_NO_VAR {
            return BCK_NO_VAR;
        }
        existing
    };
    ctx.var_hashes[v as usize] = name_hash;
    ctx.var_scopes[v as usize] = ctx.scope_depth;
    ctx.var_active_mask |= 1u64 << v;
    v
}

pub(super) fn cpu_pop_scope(ctx: &mut CpuExtractCtx, num_vars: u32) {
    for i in 0..(num_vars as usize) {
        if ((ctx.var_active_mask & (1u64 << i)) != 0) && ctx.var_scopes[i] >= ctx.scope_depth {
            ctx.var_active_mask &= !(1u64 << i);
        }
    }
    if ctx.scope_depth > 0 {
        ctx.scope_depth -= 1;
    }
}

pub(super) fn cpu_push_ctrl(
    ctx: &mut CpuExtractCtx,
    kind: u32,
    pt_a: u32,
    pt_b: u32,
    assign_target: u32,
    assign_flags: u32,
    is_tail_ctx: u32,
) {
    if ctx.ctrl_sp >= BCK_MAX_CTRL_DEPTH {
        return;
    }
    ctx.ctrl[ctx.ctrl_sp] = CpuCtrlFrame { kind, pt_a, pt_b, assign_target, assign_flags, is_tail_ctx };
    ctx.ctrl_sp += 1;
}

pub(super) fn cpu_set_ret_var(facts: &mut BckFnFacts, pt: u32, var_id: u32) {
    if pt as usize >= BCK_MAX_POINTS || var_id as usize >= BCK_MAX_VARS {
        return;
    }
    let p = pt as usize;
    facts.pt_ret_info[p] = (facts.pt_ret_info[p] & !BCK_RET_VAR_MASK) | (var_id & BCK_RET_VAR_MASK);
}

pub(super) fn cpu_skip_angles(tokens: &[Token], pos: usize, limit: usize) -> usize {
    if pos >= limit || tokens[pos].kind != TOK_LT {
        return pos;
    }
    let mut depth = 0u32;
    let mut p = pos;
    while p < limit {
        let k = tokens[p].kind;
        p += 1;
        if k == TOK_LT {
            depth += 1;
        } else if k == TOK_GT {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return p;
            }
        } else if k == TOK_SHR {
            depth = depth.saturating_sub(2);
            if depth == 0 {
                return p;
            }
        } else if k == TOK_SEMI || k == TOK_LBRACE || k == TOK_RBRACE {
            return p;
        }
    }
    p
}

pub(super) fn cpu_skip_balanced(tokens: &[Token], pos: usize, limit: usize, open_kind: u32, close_kind: u32) -> usize {
    if pos >= limit || tokens[pos].kind != open_kind {
        return pos;
    }
    let mut depth = 0u32;
    let mut p = pos;
    while p < limit {
        let k = tokens[p].kind;
        p += 1;
        if k == open_kind {
            depth += 1;
        } else if k == close_kind {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return p;
            }
        }
    }
    p
}

pub(super) fn cpu_parse_type_flags(
    tokens: &[Token],
    pos: &mut usize,
    limit: usize,
    nc_hashes: &[u32],
    nc_mask: u32,
) -> u32 {
    let mut flags = 0u32;
    if *pos >= limit {
        return flags;
    }
    let k = tokens[*pos].kind;
    if k == TOK_AMP || k == TOK_AMP_AMP {
        flags |= BCK_TY_IS_REF;
        *pos += 1;
        if *pos < limit && tokens[*pos].kind == TOK_APOSTROPHE {
            *pos += 1;
            if *pos < limit && tokens[*pos].kind == TOK_IDENT {
                *pos += 1;
            }
        }
        if *pos < limit && tokens[*pos].kind == TOK_KW_MUT {
            flags |= BCK_TY_IS_MUT_REF;
            *pos += 1;
        }
        if *pos < limit {
            let ik = tokens[*pos].kind;
            if ik == TOK_LBRACKET {
                *pos = cpu_skip_balanced(tokens, *pos, limit, TOK_LBRACKET, TOK_RBRACKET);
            } else if ik == TOK_LPAREN {
                *pos = cpu_skip_balanced(tokens, *pos, limit, TOK_LPAREN, TOK_RPAREN);
            } else if ik == TOK_IDENT || cpu_is_self_ty(tokens[*pos]) {
                *pos += 1;
                if *pos < limit && tokens[*pos].kind == TOK_LT {
                    *pos = cpu_skip_angles(tokens, *pos, limit);
                }
            }
        }
        return flags;
    }
    if k == TOK_LBRACKET {
        let end_br = cpu_skip_balanced(tokens, *pos, limit, TOK_LBRACKET, TOK_RBRACKET);
        let inner = *pos + 1;
        if inner < end_br {
            let ik = tokens[inner].kind;
            if (ik == TOK_IDENT || cpu_is_self_ty(tokens[inner]))
                && (cpu_is_self_ty(tokens[inner]) || cpu_is_noncopy_type_hash(tokens[inner].data, nc_hashes, nc_mask))
            {
                flags |= BCK_TY_IS_MOVE;
            }
        }
        *pos = end_br;
        return flags;
    }
    if k == TOK_LPAREN {
        let end_p = cpu_skip_balanced(tokens, *pos, limit, TOK_LPAREN, TOK_RPAREN);
        let mut saw_amp = false;
        for scan in (*pos + 1)..end_p {
            let tk = tokens[scan].kind;
            if tk == TOK_AMP || tk == TOK_AMP_AMP {
                saw_amp = true;
            } else if tk == TOK_COMMA {
                saw_amp = false;
            } else if !saw_amp
                && (tk == TOK_IDENT || cpu_is_self_ty(tokens[scan]))
                && (cpu_is_self_ty(tokens[scan]) || cpu_is_noncopy_type_hash(tokens[scan].data, nc_hashes, nc_mask))
            {
                flags |= BCK_TY_IS_MOVE;
            }
        }
        *pos = end_p;
        return flags;
    }
    if k == TOK_IDENT || cpu_is_self_ty(tokens[*pos]) {
        if cpu_is_self_ty(tokens[*pos]) || cpu_is_noncopy_type_hash(tokens[*pos].data, nc_hashes, nc_mask) {
            flags |= BCK_TY_IS_MOVE;
        }
        *pos += 1;
        for _ in 0..4 {
            if *pos + 1 < limit && tokens[*pos].kind == TOK_COLON_COLON {
                *pos += 1;
                if *pos < limit && tokens[*pos].kind == TOK_IDENT {
                    if cpu_is_noncopy_type_hash(tokens[*pos].data, nc_hashes, nc_mask) {
                        flags |= BCK_TY_IS_MOVE;
                    }
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        if *pos < limit && tokens[*pos].kind == TOK_LT {
            *pos = cpu_skip_angles(tokens, *pos, limit);
        }
        return flags;
    }
    if k == TOK_BANG {
        *pos += 1;
    }
    flags
}

pub(super) fn cpu_find_cond_end(tokens: &[Token], pos: usize, limit: usize, nc_hashes: &[u32], nc_mask: u32) -> usize {
    let mut p = pos;
    let mut paren = 0u32;
    let mut brack = 0u32;
    let mut brace = 0u32;
    while p < limit {
        let k = tokens[p].kind;
        if k == TOK_LPAREN {
            paren += 1;
        } else if k == TOK_RPAREN {
            paren = paren.saturating_sub(1);
        } else if k == TOK_LBRACKET {
            brack += 1;
        } else if k == TOK_RBRACKET {
            brack = brack.saturating_sub(1);
        } else if k == TOK_LBRACE {
            if paren == 0 && brack == 0 && brace == 0 {
                let mut is_struct_lit = false;
                if p > pos {
                    let prev = tokens[p - 1];
                    if (prev.kind == TOK_IDENT && cpu_hashset_contains(nc_hashes, nc_mask, prev.data))
                        || cpu_is_self_ty(prev)
                    {
                        if (p + 2 < limit && tokens[p + 1].kind == TOK_IDENT && tokens[p + 2].kind == TOK_COLON)
                            || (p + 1 < limit && tokens[p + 1].kind == TOK_RBRACE)
                        {
                            is_struct_lit = true;
                        }
                    }
                }
                if !is_struct_lit {
                    return p;
                }
            }
            brace += 1;
        } else if k == TOK_RBRACE {
            if brace > 0 {
                brace -= 1;
            } else {
                return p;
            }
        }
        p += 1;
    }
    p
}

pub(super) fn cpu_find_stmt_end(tokens: &[Token], pos: usize, limit: usize) -> usize {
    let mut p = pos;
    let mut paren = 0u32;
    let mut brack = 0u32;
    let mut brace = 0u32;
    while p < limit {
        let k = tokens[p].kind;
        if k == TOK_LPAREN {
            paren += 1;
        } else if k == TOK_RPAREN {
            paren = paren.saturating_sub(1);
        } else if k == TOK_LBRACKET {
            brack += 1;
        } else if k == TOK_RBRACKET {
            brack = brack.saturating_sub(1);
        } else if k == TOK_LBRACE {
            brace += 1;
        } else if k == TOK_RBRACE {
            if brace == 0 && paren == 0 && brack == 0 {
                return p;
            }
            brace = brace.saturating_sub(1);
        } else if k == TOK_SEMI && paren == 0 && brack == 0 && brace == 0 {
            return p;
        }
        p += 1;
    }
    p
}

pub(super) fn cpu_is_tail_after_if(
    tokens: &[Token],
    if_tok: usize,
    limit: usize,
    nc_hashes: &[u32],
    nc_mask: u32,
) -> bool {
    let mut p = if_tok;
    for _ in 0..16 {
        if p >= limit || tokens[p].kind != TOK_KW_IF {
            return false;
        }
        p += 1;
        p = cpu_find_cond_end(tokens, p, limit, nc_hashes, nc_mask);
        if p >= limit || tokens[p].kind != TOK_LBRACE {
            return false;
        }
        p = cpu_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
        if p < limit && tokens[p].kind == TOK_KW_ELSE {
            p += 1;
            if p < limit && tokens[p].kind == TOK_KW_IF {
                continue;
            }
            if p < limit && tokens[p].kind == TOK_LBRACE {
                p = cpu_skip_balanced(tokens, p, limit, TOK_LBRACE, TOK_RBRACE);
            }
            break;
        }
        break;
    }
    p < limit && tokens[p].kind == TOK_RBRACE
}

pub(super) fn cpu_range_has_ident(tokens: &[Token], start: usize, end: usize) -> bool {
    tokens[start..end].iter().any(|t| t.kind == TOK_IDENT || t.kind == TOK_KW_SELF_VAL)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_extract_fn_span(
    tokens: &[Token],
    brace_depth: &[u32],
    start: u32,
    nc_hashes: &[u32],
    nc_mask: u32,
    method_hashes: &mut [u32],
    method_kinds: &mut [u32],
    method_mask: u32,
    fn_ret_hashes: &mut [u32],
    fn_ret_kinds: &mut [u32],
    fn_ret_mask: u32,
) -> BckFnSpan {
    let n = tokens.len();
    let base_depth = brace_depth[start as usize];
    let mut sp = BckFnSpan {
        start_tok: start,
        end_tok: start,
        body_tok: BCK_INVALID_U32,
        name_tok: start,
        name_hash: 0,
        flags: if base_depth == 1 { BCK_FN_IS_METHOD } else { 0 },
        pad0: 0,
        pad1: 0,
    };

    if base_depth == 1 {
        let s_u = start as usize;
        let max_step = s_u.min(8192);
        let mut impl_tok = None;
        for step in 1..=max_step {
            let idx = s_u - step;
            if brace_depth[idx] == 0 {
                if tokens[idx].kind == TOK_KW_IMPL {
                    impl_tok = Some(idx);
                    break;
                }
                if tokens[idx].kind == TOK_RBRACE {
                    break;
                }
            }
        }
        if let Some(it) = impl_tok {
            let mut ip = it + 1;
            if ip < s_u && tokens[ip].kind == TOK_LT {
                ip = cpu_skip_angles(tokens, ip, s_u);
            }
            let mut target_tok = ip;
            for scan in ip..s_u {
                if tokens[scan].kind == TOK_LBRACE {
                    break;
                }
                if tokens[scan].kind == TOK_KW_FOR {
                    target_tok = scan + 1;
                    break;
                }
            }
            if target_tok < s_u && tokens[target_tok].kind == TOK_IDENT {
                let th = tokens[target_tok].data;
                if cpu_is_primitive_copy_hash(th)
                    || (!cpu_is_builtin_noncopy_hash(th) && !cpu_hashset_contains(nc_hashes, nc_mask, th))
                {
                    sp.flags |= BCK_FN_SELF_COPY;
                }
            }
        }
    }

    let mut p = start as usize + 1;
    if p < n && tokens[p].kind == TOK_IDENT {
        sp.name_tok = p as u32;
        sp.name_hash = tokens[p].data;
        p += 1;
    } else {
        sp.flags |= BCK_FN_SKIPPED;
        return sp;
    }

    if p < n && tokens[p].kind == TOK_LT {
        p = cpu_skip_angles(tokens, p, n);
    }

    if p < n && tokens[p].kind == TOK_LPAREN {
        let rp = cpu_skip_balanced(tokens, p, n, TOK_LPAREN, TOK_RPAREN);
        if base_depth == 1 && p + 1 < rp {
            let mut q = p + 1;
            let mut recv_kind = BCK_RECV_NONE;
            if tokens[q].kind == TOK_AMP {
                q += 1;
                if q < rp && tokens[q].kind == TOK_APOSTROPHE {
                    q += 1;
                    if q < rp && tokens[q].kind == TOK_IDENT {
                        q += 1;
                    }
                }
                if q < rp && tokens[q].kind == TOK_KW_MUT {
                    q += 1;
                    if q < rp && cpu_is_self_val(tokens[q]) {
                        recv_kind = BCK_RECV_MUT_REF;
                    }
                } else if q < rp && cpu_is_self_val(tokens[q]) {
                    recv_kind = BCK_RECV_REF;
                }
            } else if tokens[q].kind == TOK_KW_MUT {
                if q + 1 < rp && cpu_is_self_val(tokens[q + 1]) {
                    recv_kind = BCK_RECV_VALUE;
                }
            } else if cpu_is_self_val(tokens[q]) {
                recv_kind = BCK_RECV_VALUE;
            }
            if recv_kind != BCK_RECV_NONE {
                cpu_hashmap_insert(method_hashes, method_kinds, method_mask, sp.name_hash, recv_kind);
            }
        }
        p = rp;
    }

    let mut found_body = false;
    for _ in 0..512 {
        if p >= n {
            break;
        }
        let k = tokens[p].kind;
        if k == TOK_ARROW && p + 1 < n {
            let mut rpos = p + 1;
            let rflags = cpu_parse_type_flags(tokens, &mut rpos, n, nc_hashes, nc_mask);
            if (rflags & BCK_TY_IS_REF) != 0 {
                sp.flags |= BCK_FN_RETURNS_REF;
                cpu_hashmap_insert(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, sp.name_hash, BCK_FNRET_REF);
            } else if (rflags & BCK_TY_IS_MOVE) != 0 {
                cpu_hashmap_insert(fn_ret_hashes, fn_ret_kinds, fn_ret_mask, sp.name_hash, BCK_FNRET_MOVE);
            }
            p = if rpos > p { rpos } else { p + 1 };
            continue;
        } else if k == TOK_LBRACE {
            sp.body_tok = p as u32;
            found_body = true;
            break;
        } else if k == TOK_SEMI {
            sp.flags |= BCK_FN_SKIPPED;
            return sp;
        }
        p += 1;
    }

    if !found_body {
        sp.flags |= BCK_FN_SKIPPED;
        return sp;
    }

    let mut end_tok = (n - 1) as u32;
    for q in (sp.body_tok as usize + 1)..n {
        if tokens[q].kind == TOK_RBRACE && brace_depth[q] == base_depth + 1 {
            end_tok = q as u32;
            break;
        }
    }
    sp.end_tok = end_tok;
    sp
}
