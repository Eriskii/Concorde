//! CPU simulator of the 16-state SWAR parallel GPU chunk lexer for exhaustive boundary testing.

use super::super::cpu_num::{decode_char_lit_cpu, match_char_len_cpu, scan_and_parse_num_cpu, scan_num_end_cpu};
use super::super::cpu_ref::{classify_ident_or_kw_cpu, cpu_reference_lex, is_alpha, is_digit, is_ident_cont, is_ws};
use crate::bytecode::*;

pub(super) const DFA_IDENTITY: u64 = 0xFEDCBA9876543210;
pub(super) const DFA_STEP_OTHER: u64 = 0x00BBB88855533200;
pub(super) const DFA_STEP_SLASH: u64 = 0x008CC59906633221;
pub(super) const DFA_STEP_STAR: u64 = 0x00DBDABA78733250;
pub(super) const DFA_STEP_QUOTE: u64 = 0x00BBB88855530233;
pub(super) const DFA_STEP_BSLASH: u64 = 0x00BBB88855534200;
pub(super) const DFA_STEP_NEWLINE: u64 = 0x00BBB88855533000;

const ST_NORM: u32 = 0;
const ST_NORM_SLASH: u32 = 1;
const ST_LINE_CMT: u32 = 2;
const ST_STR: u32 = 3;
const ST_B1: u32 = 5;
const ST_B2: u32 = 8;
const ST_B3: u32 = 11;

pub(super) fn compose_dfa16(first: u64, second: u64) -> u64 {
    let mut out = 0u64;
    for s in 0..16u32 {
        let mid = ((first >> (s * 4)) & 0xF) as u32;
        let fin = (second >> (mid * 4)) & 0xF;
        out |= fin << (s * 4);
    }
    out
}

pub(super) fn compose_dfa16_fast(first: u64, second: u64) -> u64 {
    let f_lo = first as u32;
    let f_hi = (first >> 32) as u32;
    let mut o_lo = 0u32;
    for s in 0..8u32 {
        let mid = (f_lo >> (s * 4)) & 0xF;
        let fin = ((second >> (mid * 4)) & 0xF) as u32;
        o_lo |= fin << (s * 4);
    }
    let mut o_hi = 0u32;
    for s in 0..8u32 {
        let mid = (f_hi >> (s * 4)) & 0xF;
        let fin = ((second >> (mid * 4)) & 0xF) as u32;
        o_hi |= fin << (s * 4);
    }
    (o_lo as u64) | ((o_hi as u64) << 32)
}

fn swar_has_zero_byte(x: u32) -> u32 {
    x.wrapping_sub(0x0101_0101) & !x & 0x8080_8080
}

fn swar_special_mask(w: u32) -> u32 {
    let x0 = w ^ 0x2F2F_2F2F;
    let x1 = w ^ 0x2A2A_2A2A;
    let x2 = w ^ 0x2222_2222;
    let x3 = w ^ 0x5C5C_5C5C;
    let x4 = w ^ 0x0A0A_0A0A;
    let m = (x0.wrapping_sub(0x0101_0101) & !x0)
        | (x1.wrapping_sub(0x0101_0101) & !x1)
        | (x2.wrapping_sub(0x0101_0101) & !x2)
        | (x3.wrapping_sub(0x0101_0101) & !x3)
        | (x4.wrapping_sub(0x0101_0101) & !x4);
    m & 0x8080_8080
}

fn dfa_apply_byte(map: &mut u64, prev_other: &mut bool, c: u8) {
    let (step, is_spec) = match c {
        b'/' => (DFA_STEP_SLASH, true),
        b'*' => (DFA_STEP_STAR, true),
        b'"' => (DFA_STEP_QUOTE, true),
        b'\\' => (DFA_STEP_BSLASH, true),
        b'\n' => (DFA_STEP_NEWLINE, true),
        _ => (DFA_STEP_OTHER, false),
    };
    if is_spec || !*prev_other {
        *map = compose_dfa16_fast(*map, step);
        *prev_other = !is_spec;
    }
}

fn dfa_step_fast(st: u32, c: u8) -> u32 {
    let m = match c {
        b'/' => DFA_STEP_SLASH,
        b'*' => DFA_STEP_STAR,
        b'"' => DFA_STEP_QUOTE,
        b'\\' => DFA_STEP_BSLASH,
        b'\n' => DFA_STEP_NEWLINE,
        _ => DFA_STEP_OTHER,
    };
    ((m >> (st * 4)) & 0xF) as u32
}

fn is_op_char_sim(c: u8) -> bool {
    matches!(c, b'+' | b'-' | b'*' | b'%' | b'&' | b'|' | b'^' | b'!' | b'=' | b'<' | b'>' | b':' | b'.')
}

fn match_op_len_sim(src: &[u8], p: usize) -> usize {
    let c0 = src[p];
    let c1 = if p + 1 < src.len() { src[p + 1] } else { 0 };
    let c2 = if p + 2 < src.len() { src[p + 2] } else { 0 };
    match c0 {
        b'+' | b'*' | b'%' | b'^' | b'!' => {
            if c1 == b'=' {
                2
            } else {
                1
            }
        }
        b'-' => {
            if c1 == b'>' || c1 == b'=' {
                2
            } else {
                1
            }
        }
        b'=' => {
            if c1 == b'=' || c1 == b'>' {
                2
            } else {
                1
            }
        }
        b'&' => {
            if c1 == b'&' || c1 == b'=' {
                2
            } else {
                1
            }
        }
        b'|' => {
            if c1 == b'|' || c1 == b'=' {
                2
            } else {
                1
            }
        }
        b'<' => {
            if c1 == b'<' && c2 == b'=' {
                3
            } else if c1 == b'<' || c1 == b'=' {
                2
            } else {
                1
            }
        }
        b'>' => {
            if c1 == b'>' && c2 == b'=' {
                3
            } else if c1 == b'>' || c1 == b'=' {
                2
            } else {
                1
            }
        }
        b':' => {
            if c1 == b':' {
                2
            } else {
                1
            }
        }
        b'.' => {
            if c1 == b'.' && c2 == b'=' {
                3
            } else if c1 == b'.' {
                2
            } else {
                1
            }
        }
        _ => 1,
    }
}

fn match_char_len_sim(src: &[u8], p: usize) -> usize {
    match_char_len_cpu(src, p)
}

fn sim_lex_sync_start(src: &[u8], cid: usize, start: usize, end: usize, mut st: u32) -> (usize, u32) {
    let mut p = start;
    if cid > 0 && p < end {
        if st == ST_NORM || st == ST_NORM_SLASH {
            let mut tick_before = false;
            let back_base = start - 11;
            for d in 0..11usize {
                if src[back_base + d] == b'\'' {
                    tick_before = true;
                }
            }
            let mut tick_after = false;
            for d in 0..11usize {
                if start + d < src.len() && src[start + d] == b'\'' {
                    tick_after = true;
                }
            }
            if tick_before && tick_after {
                let win = start - 64;
                let mut safe = win;
                let mut prev_c = src[win];
                if prev_c == b'\n' {
                    safe = win + 1;
                }
                for i in 1..64usize {
                    let ci = src[win + i];
                    let next_c = if win + i + 1 < src.len() { src[win + i + 1] } else { 0 };
                    if ci == b'\n'
                        || ((ci == b'"' || ci == b';' || ci == b',' || ci == b' ')
                            && prev_c != b'\''
                            && prev_c != b'\\'
                            && next_c != b'\'')
                    {
                        safe = win + i + 1;
                    }
                    prev_c = ci;
                }
                let mut k = safe;
                for _ in 0..64 {
                    if k >= start {
                        break;
                    }
                    if src[k] == b'\'' {
                        k += match_char_len_sim(src, k);
                    } else {
                        k += 1;
                    }
                }
                if k > p {
                    return (k, ST_NORM);
                }
            }
        }

        if st == ST_NORM_SLASH {
            match src[p] {
                b'/' => {
                    p += 1;
                    st = ST_LINE_CMT;
                }
                b'*' => {
                    p += 1;
                    st = ST_B1;
                }
                b'=' => {
                    p += 1;
                    st = ST_NORM;
                }
                _ => {
                    st = ST_NORM;
                }
            }
        } else if st == ST_NORM {
            let prev = src[start - 1];
            let cur = src[p];
            let is_nf = |b: u8| is_ident_cont(b) || b == b'.' || b == b'+' || b == b'-';
            if is_nf(prev) && is_nf(cur) {
                let win = start - 48;
                let mut run_start = start;
                for i in 0..48usize {
                    if is_nf(src[win + i]) {
                        if run_start == start {
                            run_start = win + i;
                        }
                    } else {
                        run_start = start;
                    }
                }
                if run_start == win && is_ident_cont(prev) && is_ident_cont(cur) {
                    while p < end && is_ident_cont(src[p]) {
                        p += 1;
                    }
                } else {
                    let mut k = run_start;
                    for _ in 0..48 {
                        if k >= start {
                            break;
                        }
                        let ck = src[k];
                        if is_digit(ck) {
                            k = scan_num_end_cpu(src, k);
                        } else if is_ident_cont(ck) {
                            k += 1;
                            while k < src.len() && is_ident_cont(src[k]) {
                                k += 1;
                            }
                        } else {
                            k += match_op_len_sim(src, k);
                        }
                    }
                    if k > p {
                        p = k;
                    }
                }
            } else if prev == b'b' && cur == b'\'' && !is_ident_cont(src[start - 2]) {
                let clen = match_char_len_sim(src, p);
                if clen >= 3 {
                    p += clen;
                }
            } else if prev == b'b' && cur == b'"' && !is_ident_cont(src[start - 2]) {
                p += 1;
                while p < src.len() {
                    if src[p] == b'\\' && p + 1 < src.len() {
                        p += 2;
                    } else if src[p] == b'"' {
                        p += 1;
                        break;
                    } else {
                        p += 1;
                    }
                }
            } else if is_op_char_sim(prev) && is_op_char_sim(cur) {
                let win = start - 32;
                let mut run_start = start;
                for i in 0..32usize {
                    if is_op_char_sim(src[win + i]) {
                        if run_start == start {
                            run_start = win + i;
                        }
                    } else {
                        run_start = start;
                    }
                }
                if run_start < start
                    && src[run_start] == b'='
                    && src[run_start - 1] == b'/'
                    && src[run_start - 2] != b'*'
                {
                    run_start += 1;
                }
                let mut k = run_start;
                for _ in 0..32 {
                    if k >= start {
                        break;
                    }
                    k += match_op_len_sim(src, k);
                }
                if k > p {
                    p = k;
                }
            }
        }
    }
    (p, st)
}

/// Simulates the full 5-pass GPU parallel lexer (`lex_fast_dfa` -> `scan_dfa` -> `lex_fast_count` -> `lex_fast_emit`)
/// with arbitrary chunk size (64 or 256) on CPU to prove mathematical equivalence to `cpu_reference_lex`.
pub(super) fn sim_parallel_gpu_lex(src: &[u8], chunk_size: usize) -> Vec<(u32, u32, u32, u32, u32)> {
    if src.is_empty() {
        return Vec::new();
    }
    let n = src.len();
    let padded_len = n.next_multiple_of(16);
    let mut padded = vec![0u8; padded_len];
    padded[..n].copy_from_slice(src);
    let words: Vec<u32> = padded.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

    let num_chunks = n.div_ceil(chunk_size);
    let mut chunk_dfas = vec![0u64; num_chunks];

    // Pass 1A: SWAR uint4 DFA per chunk
    for cid in 0..num_chunks {
        let start = cid * chunk_size;
        let end = (start + chunk_size).min(n);
        let mut map = DFA_IDENTITY;
        let mut prev_other = false;

        if chunk_size == 64 && start + 64 <= n {
            let bw = cid * 16;
            for vi in 0..4usize {
                let v = [words[bw + vi * 4], words[bw + vi * 4 + 1], words[bw + vi * 4 + 2], words[bw + vi * 4 + 3]];
                let m = [
                    swar_special_mask(v[0]),
                    swar_special_mask(v[1]),
                    swar_special_mask(v[2]),
                    swar_special_mask(v[3]),
                ];
                if (m[0] | m[1] | m[2] | m[3]) == 0 {
                    if !prev_other {
                        map = compose_dfa16_fast(map, DFA_STEP_OTHER);
                        prev_other = true;
                    }
                } else {
                    for k in 0..4 {
                        if m[k] == 0 {
                            if !prev_other {
                                map = compose_dfa16_fast(map, DFA_STEP_OTHER);
                                prev_other = true;
                            }
                        } else {
                            for b in v[k].to_le_bytes() {
                                dfa_apply_byte(&mut map, &mut prev_other, b);
                            }
                        }
                    }
                }
            }
        } else {
            for &b in &src[start..end] {
                dfa_apply_byte(&mut map, &mut prev_other, b);
            }
        }
        chunk_dfas[cid] = map;
    }

    // Pass 1B: Exclusive DFA prefix scan
    let mut scanned = vec![DFA_IDENTITY; num_chunks];
    let mut acc = DFA_IDENTITY;
    for cid in 0..num_chunks {
        scanned[cid] = acc;
        acc = compose_dfa16(acc, chunk_dfas[cid]);
    }

    // Pass 1C & 1E: Per-chunk parallel count & emit (must agree 1:1!)
    let mut out = Vec::new();
    for cid in 0..num_chunks {
        let start = cid * chunk_size;
        let end = (start + chunk_size).min(n);
        let entry_st = (scanned[cid] & 0xF) as u32;
        let (mut p, mut st) = sim_lex_sync_start(src, cid, start, end, entry_st);

        let mut chunk_toks = Vec::new();
        for _guard in 0..=chunk_size {
            if p >= end {
                break;
            }
            if st != ST_NORM {
                if st == ST_LINE_CMT {
                    while p < end && (p & 3) != 0 && src[p] != b'\n' {
                        p += 1;
                    }
                    if (p & 3) == 0 {
                        while p + 4 <= end && swar_has_zero_byte(words[p >> 2] ^ 0x0A0A_0A0A) == 0 {
                            p += 4;
                        }
                        while p < end && src[p] != b'\n' {
                            p += 1;
                        }
                    }
                    if p < end {
                        st = ST_NORM;
                        p += 1;
                    }
                } else if st == ST_STR {
                    while p < end && (p & 3) != 0 && src[p] != b'"' && src[p] != b'\\' {
                        p += 1;
                    }
                    if (p & 3) == 0 {
                        while p + 4 <= end {
                            let w = words[p >> 2];
                            if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) != 0 {
                                break;
                            }
                            p += 4;
                        }
                        while p < end && src[p] != b'"' && src[p] != b'\\' {
                            p += 1;
                        }
                    }
                    if p < end {
                        st = dfa_step_fast(st, src[p]);
                        p += 1;
                    }
                } else if st == ST_B1 || st == ST_B2 || st == ST_B3 {
                    while p < end && (p & 3) != 0 && src[p] != b'/' && src[p] != b'*' {
                        p += 1;
                    }
                    if (p & 3) == 0 {
                        while p + 4 <= end {
                            let w = words[p >> 2];
                            if (swar_has_zero_byte(w ^ 0x2F2F_2F2F) | swar_has_zero_byte(w ^ 0x2A2A_2A2A)) != 0 {
                                break;
                            }
                            p += 4;
                        }
                        while p < end && src[p] != b'/' && src[p] != b'*' {
                            p += 1;
                        }
                    }
                    if p < end {
                        st = dfa_step_fast(st, src[p]);
                        p += 1;
                    }
                } else {
                    st = dfa_step_fast(st, src[p]);
                    p += 1;
                }
                continue;
            }

            let c = src[p];
            if is_ws(c) {
                p += 1;
                if p < end && is_ws(src[p]) {
                    while p < end && (p & 3) != 0 && is_ws(src[p]) {
                        p += 1;
                    }
                    if (p & 3) == 0 {
                        while p + 4 <= end && words[p >> 2] == 0x2020_2020 {
                            p += 4;
                        }
                        while p < end && is_ws(src[p]) {
                            p += 1;
                        }
                    }
                }
            } else if is_alpha(c) {
                if c == b'b' && p + 1 < n && src[p + 1] == b'\'' {
                    let clen = match_char_len_sim(src, p + 1);
                    if clen >= 3 {
                        let td = decode_char_lit_cpu(src, p + 1, clen);
                        chunk_toks.push((TOK_CHAR, p as u32, (1 + clen) as u32, td, 1));
                        p += 1 + clen;
                        continue;
                    }
                } else if c == b'b' && p + 1 < n && src[p + 1] == b'"' {
                    let s = p;
                    p += 2;
                    while p < n {
                        if (p & 3) == 0 && p + 4 <= n {
                            let w = words[p >> 2];
                            if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) == 0 {
                                p += 4;
                                continue;
                            }
                        }
                        if src[p] == b'\\' && p + 1 < n {
                            p += 2;
                        } else if src[p] == b'"' {
                            p += 1;
                            break;
                        } else {
                            p += 1;
                        }
                    }
                    chunk_toks.push((TOK_STRING, s as u32, (p - s) as u32, 0, 1));
                    continue;
                }
                let s = p;
                p += 1;
                while p < n && is_ident_cont(src[p]) {
                    p += 1;
                }
                let kind = classify_ident_or_kw_cpu(&src[s..p]);
                let data = if kind == TOK_IDENT { fnv1a_32(&src[s..p]) } else { 0 };
                chunk_toks.push((kind, s as u32, (p - s) as u32, data, 0));
            } else if is_digit(c) {
                let s = p;
                let (next_p, nkind, val) = scan_and_parse_num_cpu(src, s);
                p = next_p;
                chunk_toks.push((nkind, s as u32, (p - s) as u32, (val & 0xFFFF_FFFF) as u32, (val >> 32) as u32));
            } else if c == b'/' {
                let c1 = if p + 1 < n { src[p + 1] } else { 0 };
                if c1 == b'/' {
                    p += 2;
                    st = ST_LINE_CMT;
                } else if c1 == b'*' {
                    p += 2;
                    st = ST_B1;
                } else {
                    let (tk, tl) = if c1 == b'=' { (TOK_SLASH_EQ, 2) } else { (TOK_SLASH, 1) };
                    chunk_toks.push((tk, p as u32, tl as u32, 0, 0));
                    p += tl;
                }
            } else if c == b'"' {
                let s = p;
                p += 1;
                while p < n {
                    if (p & 3) == 0 && p + 4 <= n {
                        let w = words[p >> 2];
                        if (swar_has_zero_byte(w ^ 0x2222_2222) | swar_has_zero_byte(w ^ 0x5C5C_5C5C)) == 0 {
                            p += 4;
                            continue;
                        }
                    }
                    if src[p] == b'\\' && p + 1 < n {
                        p += 2;
                    } else if src[p] == b'"' {
                        p += 1;
                        break;
                    } else {
                        p += 1;
                    }
                }
                chunk_toks.push((TOK_STRING, s as u32, (p - s) as u32, 0, 0));
            } else if c == b'\'' {
                let clen = match_char_len_sim(src, p);
                let (tk, td) =
                    if clen >= 3 { (TOK_CHAR, decode_char_lit_cpu(src, p, clen)) } else { (TOK_APOSTROPHE, 0) };
                chunk_toks.push((tk, p as u32, clen as u32, td, 0));
                p += clen;
            } else if is_op_char_sim(c) {
                let tl = match_op_len_sim(src, p);
                // Reuse cpu_reference_lex on the slice for kind
                let one = cpu_reference_lex(&src[p..p + tl]);
                chunk_toks.push((one[0].0, p as u32, tl as u32, 0, 0));
                p += tl;
            } else {
                let one = cpu_reference_lex(&src[p..p + 1]);
                chunk_toks.push((one[0].0, p as u32, 1, 0, 0));
                p += 1;
            }
        }
        out.extend_from_slice(&chunk_toks);
    }
    out
}
