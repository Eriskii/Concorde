//! String literal & const-array `.rodata` extraction and trait default-method synthesis.

use std::collections::{HashMap, HashSet};

use crate::bytecode::*;
use crate::ir::{ImplHeader, TraitDef};

pub fn extract_string_rodata(src: &[u8], tokens: &[Token]) -> (Vec<u8>, Option<(Vec<u32>, Vec<u32>)>) {
    const HASH_STATIC: u32 = 0xd290_c23b;
    let has_str = tokens.iter().any(|t| t.kind == TOK_STRING);
    let has_const_kw = tokens.iter().any(|t| t.kind == TOK_KW_CONST || (t.kind == TOK_IDENT && t.data == HASH_STATIC));
    if !has_str && !has_const_kw {
        return (Vec::new(), None);
    }
    let mut rodata = Vec::new();
    let mut offs = vec![0u32; tokens.len()];
    let mut lens = vec![0u32; tokens.len()];
    let mut any_emitted = false;

    for (i, t) in tokens.iter().enumerate() {
        if t.kind != TOK_STRING {
            continue;
        }
        any_emitted = true;
        let start = (t.offset as usize).min(src.len());
        let end = (start + t.len as usize).min(src.len());
        let raw = &src[start..end];
        let inner = if raw.len() >= 3 && raw[0] == b'b' && raw[1] == b'"' && raw[raw.len() - 1] == b'"' {
            &raw[2..raw.len() - 1]
        } else if raw.len() >= 2 && raw[0] == b'"' && raw[raw.len() - 1] == b'"' {
            &raw[1..raw.len() - 1]
        } else {
            raw
        };
        let str_off = rodata.len() as u32;
        let mut k = 0usize;
        while k < inner.len() {
            if inner[k] == b'\\' && k + 1 < inner.len() {
                match inner[k + 1] {
                    b'n' => {
                        rodata.push(b'\n');
                        k += 2;
                    }
                    b'r' => {
                        rodata.push(b'\r');
                        k += 2;
                    }
                    b't' => {
                        rodata.push(b'\t');
                        k += 2;
                    }
                    b'\\' => {
                        rodata.push(b'\\');
                        k += 2;
                    }
                    b'"' => {
                        rodata.push(b'"');
                        k += 2;
                    }
                    b'\'' => {
                        rodata.push(b'\'');
                        k += 2;
                    }
                    b'0' => {
                        rodata.push(0);
                        k += 2;
                    }
                    b'x' if k + 3 < inner.len() => {
                        let hi = hex_nibble(inner[k + 2]);
                        let lo = hex_nibble(inner[k + 3]);
                        if let (Some(h), Some(l)) = (hi, lo) {
                            rodata.push((h << 4) | l);
                            k += 4;
                        } else {
                            rodata.push(inner[k + 1]);
                            k += 2;
                        }
                    }
                    b'u' if k + 3 < inner.len() && inner[k + 2] == b'{' => {
                        let mut q = k + 3;
                        let mut cp = 0u32;
                        let mut digits = 0u32;
                        while q < inner.len() && digits < 6 {
                            if let Some(d) = hex_nibble(inner[q]) {
                                cp = (cp << 4) | (d as u32);
                                q += 1;
                                digits += 1;
                            } else {
                                break;
                            }
                        }
                        if digits >= 1 && q < inner.len() && inner[q] == b'}' {
                            if let Some(ch) = char::from_u32(cp) {
                                let mut buf = [0u8; 4];
                                rodata.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                            k = q + 1;
                        } else {
                            rodata.push(inner[k + 1]);
                            k += 2;
                        }
                    }
                    other => {
                        rodata.push(other);
                        k += 2;
                    }
                }
            } else {
                rodata.push(inner[k]);
                k += 1;
            }
        }
        let str_len = (rodata.len() as u32) - str_off;
        offs[i] = str_off;
        lens[i] = str_len;
    }

    if has_const_kw && extract_const_arrays_into_rodata(src, tokens, &mut rodata, &mut offs, &mut lens) {
        any_emitted = true;
    }

    if !any_emitted {
        return (Vec::new(), None);
    }
    (rodata, Some((offs, lens)))
}

fn parse_const_atom_from_src(
    src: &[u8],
    tok: &Token,
    scalar_consts: &HashMap<u32, u64>,
    is_float: bool,
) -> Option<u64> {
    let s = (tok.offset as usize).min(src.len());
    let e = (s + tok.len as usize).min(src.len());
    let raw = std::str::from_utf8(&src[s..e]).ok()?;
    match tok.kind {
        TOK_INT | TOK_INT_U64 | TOK_INT_U32 | TOK_INT_U8 | TOK_INT_I32 => {
            let trimmed = raw
                .trim_end_matches("u64")
                .trim_end_matches("i64")
                .trim_end_matches("u32")
                .trim_end_matches("i32")
                .trim_end_matches("u8")
                .trim_end_matches("usize")
                .trim_end_matches("isize");
            let clean: String = trimmed.chars().filter(|&c| c != '_').collect();
            let v = if let Some(h) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
                u64::from_str_radix(h, 16).ok()?
            } else if let Some(b) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
                u64::from_str_radix(b, 2).ok()?
            } else if let Some(o) = clean.strip_prefix("0o").or_else(|| clean.strip_prefix("0O")) {
                u64::from_str_radix(o, 8).ok()?
            } else {
                clean.parse::<u64>().ok()?
            };
            Some(if is_float { (v as f64).to_bits() } else { v })
        }
        TOK_FLOAT => {
            let clean: String =
                raw.trim_end_matches("f64").trim_end_matches("f32").chars().filter(|&c| c != '_').collect();
            Some(clean.parse::<f64>().ok()?.to_bits())
        }
        TOK_CHAR => Some(tok.data as u64),
        TOK_KW_TRUE => Some(1),
        TOK_KW_FALSE => Some(0),
        TOK_IDENT => scalar_consts.get(&tok.data).copied(),
        _ => None,
    }
}

fn eval_const_slice_expr(src: &[u8], toks: &[Token], scalar_consts: &HashMap<u32, u64>, is_float: bool) -> Option<u64> {
    if toks.is_empty() {
        return None;
    }
    if is_float {
        if toks.len() == 2 && toks[0].kind == TOK_MINUS {
            let v = parse_const_atom_from_src(src, &toks[1], scalar_consts, true)?;
            return Some(v ^ (1u64 << 63));
        }
        if toks.len() == 1 {
            return parse_const_atom_from_src(src, &toks[0], scalar_consts, true);
        }
        return None;
    }
    // Simple shunting-yard integer constant evaluator (matches `fe_eval_const_expr` precedence).
    let mut vals: Vec<i64> = Vec::new();
    let mut ops: Vec<(u32, u8)> = Vec::new();
    let mut expect_val = true;

    let apply = |op: u32, vals: &mut Vec<i64>| -> Option<()> {
        match op {
            1001 => {
                let v = vals.pop()?;
                vals.push(v.wrapping_neg());
            }
            1002 => {
                let v = vals.pop()?;
                vals.push(!v);
            }
            _ => {
                let r = vals.pop()?;
                let l = vals.pop()?;
                let res = match op {
                    TOK_PLUS => l.wrapping_add(r),
                    TOK_MINUS => l.wrapping_sub(r),
                    TOK_STAR => l.wrapping_mul(r),
                    TOK_SLASH => {
                        if r != 0 {
                            l.wrapping_div(r)
                        } else {
                            0
                        }
                    }
                    TOK_PERCENT => {
                        if r != 0 {
                            l.wrapping_rem(r)
                        } else {
                            0
                        }
                    }
                    TOK_SHL => ((l as u64) << ((r as u32) & 63)) as i64,
                    TOK_SHR => l >> ((r as u32) & 63),
                    TOK_AMP => l & r,
                    TOK_CARET => l ^ r,
                    TOK_PIPE => l | r,
                    _ => return None,
                };
                vals.push(res);
            }
        }
        Some(())
    };

    for t in toks {
        if expect_val {
            match t.kind {
                TOK_LPAREN => ops.push((TOK_LPAREN, 0)),
                TOK_MINUS => ops.push((1001, 13)),
                TOK_BANG | TOK_TILDE => ops.push((1002, 13)),
                TOK_PLUS => {}
                _ => {
                    let v = parse_const_atom_from_src(src, t, scalar_consts, false)?;
                    vals.push(v as i64);
                    expect_val = false;
                }
            }
        } else if t.kind == TOK_RPAREN {
            while let Some((op, _)) = ops.pop() {
                if op == TOK_LPAREN {
                    break;
                }
                apply(op, &mut vals)?;
            }
        } else {
            let prec = match t.kind {
                TOK_STAR | TOK_SLASH | TOK_PERCENT => 11,
                TOK_PLUS | TOK_MINUS => 10,
                TOK_SHL | TOK_SHR => 9,
                TOK_AMP => 8,
                TOK_CARET => 7,
                TOK_PIPE => 6,
                _ => return None,
            };
            while let Some(&(_, p)) = ops.last() {
                if p < prec {
                    break;
                }
                let (op, _) = ops.pop().unwrap();
                apply(op, &mut vals)?;
            }
            ops.push((t.kind, prec));
            expect_val = true;
        }
    }
    while let Some((op, _)) = ops.pop() {
        if op == TOK_LPAREN {
            return None;
        }
        apply(op, &mut vals)?;
    }
    if vals.len() == 1 { Some(vals[0] as u64) } else { None }
}

pub(super) fn extract_const_arrays_into_rodata(
    src: &[u8],
    tokens: &[Token],
    rodata: &mut Vec<u8>,
    offs: &mut [u32],
    lens: &mut [u32],
) -> bool {
    const HASH_STATIC: u32 = 0xd290_c23b;
    const HASH_U8: u32 = 0x0b42_b2f8;
    const HASH_F64: u32 = 0x0043_5aeb;
    const HASH_F32: u32 = 0x8437_5ec4;

    let mut scalar_consts: HashMap<u32, u64> = HashMap::new();
    let mut emitted_any = false;
    let mut brace_depth = 0u32;
    let n = tokens.len();
    let mut i = 0usize;

    while i < n {
        let k = tokens[i].kind;
        if k == TOK_LBRACE {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if k == TOK_RBRACE {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        let is_const_or_static = brace_depth == 0
            && (k == TOK_KW_CONST
                || (k == TOK_IDENT
                    && tokens[i].data == HASH_STATIC
                    && (i == 0 || tokens[i - 1].kind != TOK_APOSTROPHE)));
        if !is_const_or_static || i + 3 >= n || tokens[i + 1].kind != TOK_IDENT || tokens[i + 2].kind != TOK_COLON {
            i += 1;
            continue;
        }

        let name_tok = i + 1;
        let name_hash = tokens[name_tok].data;

        if tokens[i + 3].kind != TOK_LBRACKET {
            // Track scalar top-level consts so array initializers can reference them!
            let mut p = i + 3;
            let mut is_f = false;
            if tokens[p].kind == TOK_IDENT && (tokens[p].data == HASH_F64 || tokens[p].data == HASH_F32) {
                is_f = true;
            }
            while p < n && tokens[p].kind != TOK_EQ && tokens[p].kind != TOK_SEMI {
                p += 1;
            }
            if p < n && tokens[p].kind == TOK_EQ {
                let eq_start = p + 1;
                let mut q = eq_start;
                let mut bd = 0u32;
                while q < n {
                    if matches!(tokens[q].kind, TOK_LBRACKET | TOK_LPAREN) {
                        bd += 1;
                    } else if matches!(tokens[q].kind, TOK_RBRACKET | TOK_RPAREN) {
                        bd = bd.saturating_sub(1);
                    } else if tokens[q].kind == TOK_SEMI && bd == 0 {
                        break;
                    }
                    q += 1;
                }
                if let Some(v) = eval_const_slice_expr(src, &tokens[eq_start..q], &scalar_consts, is_f) {
                    scalar_consts.insert(name_hash, v);
                }
                i = (q + 1).min(n);
                continue;
            }
            i += 1;
            continue;
        }

        // `const|static NAME: [ElemTy; N] = [ ... ];`
        let mut p = i + 4;
        if p + 4 >= n || tokens[p].kind != TOK_IDENT {
            i += 1;
            continue;
        }
        let elem_hash = tokens[p].data;
        let is_u8 = elem_hash == HASH_U8;
        let is_float = elem_hash == HASH_F64 || elem_hash == HASH_F32;
        p += 1;
        if p >= n || tokens[p].kind != TOK_SEMI {
            i += 1;
            continue;
        }
        p += 1;
        let Some(arr_len_u64) = parse_const_atom_from_src(src, &tokens[p], &scalar_consts, false) else {
            i += 1;
            continue;
        };
        let arr_len = arr_len_u64 as usize;
        p += 1;
        if p + 2 >= n
            || tokens[p].kind != TOK_RBRACKET
            || tokens[p + 1].kind != TOK_EQ
            || tokens[p + 2].kind != TOK_LBRACKET
        {
            i += 1;
            continue;
        }
        let body_start = p + 3;
        let mut q = body_start;
        let mut bd = 1u32;
        while q < n && bd > 0 {
            if tokens[q].kind == TOK_LBRACKET {
                bd += 1;
            } else if tokens[q].kind == TOK_RBRACKET {
                bd -= 1;
                if bd == 0 {
                    break;
                }
            }
            q += 1;
        }
        if bd != 0 {
            i += 1;
            continue;
        }
        let body = &tokens[body_start..q];

        // Check for repeat syntax `[val; N]` at depth 0 inside body.
        let mut semi_pos = None;
        let mut pd = 0u32;
        for (bi, bt) in body.iter().enumerate() {
            if matches!(bt.kind, TOK_LPAREN | TOK_LBRACKET) {
                pd += 1;
            } else if matches!(bt.kind, TOK_RPAREN | TOK_RBRACKET) {
                pd = pd.saturating_sub(1);
            } else if bt.kind == TOK_SEMI && pd == 0 {
                semi_pos = Some(bi);
                break;
            }
        }

        let mut values: Vec<u64> = Vec::with_capacity(arr_len);
        if let Some(sp) = semi_pos {
            if let Some(val) = eval_const_slice_expr(src, &body[..sp], &scalar_consts, is_float) {
                values.resize(arr_len, val);
            }
        } else {
            let mut cur_start = 0usize;
            let mut pd2 = 0u32;
            for bi in 0..=body.len() {
                let at_sep = bi == body.len() || (body[bi].kind == TOK_COMMA && pd2 == 0);
                if !at_sep {
                    if matches!(body[bi].kind, TOK_LPAREN | TOK_LBRACKET) {
                        pd2 += 1;
                    } else if matches!(body[bi].kind, TOK_RPAREN | TOK_RBRACKET) {
                        pd2 = pd2.saturating_sub(1);
                    }
                    continue;
                }
                let slice = &body[cur_start..bi];
                if !slice.is_empty() {
                    if let Some(v) = eval_const_slice_expr(src, slice, &scalar_consts, is_float) {
                        values.push(v);
                    }
                }
                cur_start = bi + 1;
            }
        }

        if values.len() == arr_len {
            // 8-byte align every const array in `.rodata`!
            while (rodata.len() & 7) != 0 {
                rodata.push(0);
            }
            let arr_off = rodata.len() as u32;
            if is_u8 {
                for &v in &values {
                    rodata.push(v as u8);
                }
                while (rodata.len() & 7) != 0 {
                    rodata.push(0);
                }
            } else {
                for &v in &values {
                    rodata.extend_from_slice(&v.to_le_bytes());
                }
            }
            offs[name_tok] = arr_off;
            lens[name_tok] = (rodata.len() as u32) - arr_off;
            emitted_any = true;
        }
        i = (q + 1).min(n);
    }
    emitted_any
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Filter out `fn` declarations nested inside `trait { ... }` blocks and synthesize entries for
/// un-overridden default trait methods onto each `impl Trait for Type`.
pub fn synthesize_trait_fns(
    tokens: &[Token],
    brace_depth: &[u32],
    raw_fn_starts: &[u32],
    traits: &[TraitDef],
    impls: &[ImplHeader],
) -> (Vec<u32>, Vec<u32>) {
    let mut final_starts = Vec::with_capacity(raw_fn_starts.len());
    let mut forced_impls = Vec::with_capacity(raw_fn_starts.len());

    // Keep all non-trait-nested functions (free functions + impl methods) with `forced_impl = u32::MAX`.
    for &fn_tok in raw_fn_starts {
        let in_trait = traits.iter().any(|td| td.error_code == ERR_NONE && fn_tok > td.body_tok && fn_tok < td.end_tok);
        if !in_trait {
            final_starts.push(fn_tok);
            forced_impls.push(u32::MAX);
        }
    }

    // Discover default trait methods (depth-1 `fn` inside trait block whose signature ends with `{` before `;`).
    let mut trait_defaults: Vec<Vec<(u32, u32)>> = vec![Vec::new(); traits.len()];
    for (tid, td) in traits.iter().enumerate() {
        if td.error_code != ERR_NONE || td.body_tok >= td.end_tok {
            continue;
        }
        let mut p = td.body_tok as usize + 1;
        let end = (td.end_tok as usize).min(tokens.len());
        while p < end {
            if tokens[p].kind == TOK_KW_FN && brace_depth[p] == 1 {
                let fn_tok = p as u32;
                let name_hash = if p + 1 < end && tokens[p + 1].kind == TOK_IDENT { tokens[p + 1].data } else { 0 };
                // Scan forward at depth 1 to check whether this trait method has a `{` default body or `;`.
                let mut q = p + 1;
                let mut has_body = false;
                while q < end {
                    if brace_depth[q] == 1 && tokens[q].kind == TOK_LBRACE {
                        has_body = true;
                        break;
                    }
                    if brace_depth[q] == 1 && tokens[q].kind == TOK_SEMI {
                        break;
                    }
                    q += 1;
                }
                if has_body && name_hash != 0 {
                    trait_defaults[tid].push((fn_tok, name_hash));
                }
            }
            p += 1;
        }
    }

    // For each valid `impl Trait for Target`, synthesize any un-overridden default trait methods!
    for (iid, ih) in impls.iter().enumerate() {
        if ih.error_code != ERR_NONE || ih.trait_id == u32::MAX {
            continue;
        }
        let tid = ih.trait_id as usize;
        if tid >= trait_defaults.len() || trait_defaults[tid].is_empty() {
            continue;
        }
        let mut defined = HashSet::new();
        let mut p = ih.body_tok as usize + 1;
        let end = (ih.end_tok as usize).min(tokens.len());
        while p < end {
            if tokens[p].kind == TOK_KW_FN && brace_depth[p] == 1 && p + 1 < end && tokens[p + 1].kind == TOK_IDENT {
                defined.insert(tokens[p + 1].data);
            }
            p += 1;
        }
        for &(m_fn_tok, m_hash) in &trait_defaults[tid] {
            if !defined.contains(&m_hash) {
                final_starts.push(m_fn_tok);
                forced_impls.push(iid as u32);
            }
        }
    }

    (final_starts, forced_impls)
}
