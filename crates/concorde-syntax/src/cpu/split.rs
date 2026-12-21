//! Cutting big groups into chunk units on the CPU: `OP_SPLITIF` and `OP_SPLITBODY`, ports of the `SPLITIF` case of
//! `shaders/parse.metal` and of `shaders/parse_split.metal`.
//!
//! The shader scans twice (once to count the cuts, once to queue the chunks). Here a scan collects the chunks into
//! the worker's batch as it goes, and the batch is queued only when the shader's decision after the counting scan
//! says so, so the chunks queued are the same.

use super::env::Env;
use super::look::{View, glue, is_close_c, is_open_c};
use crate::classes as c;
use crate::isa::*;

/// What a splitting instruction did.
pub enum Split {
    /// Nothing was queued: continue with the next instruction.
    Fall,
    /// Chunks were queued and the group was consumed: continue at the instruction's target with `pos` set here.
    Jump(u32),
    /// The unit table is full.
    Fail,
}

/// `OP_SPLITIF`: cuts an item list at item boundaries into chunks of about `chunk` tokens.
pub fn split_items(env: &Env, batch: &mut Vec<[u32; 4]>, pos: u32, end: u32, par: u32) -> Split {
    if end.wrapping_sub(pos) < env.split_big {
        return Split::Fall;
    }
    let v = env.v;
    let (mut cs, mut p) = (pos, pos);
    let (mut any, mut prev_sep) = (false, false);
    batch.clear();
    while p < end {
        let cl = v.cls(p);
        if prev_sep && p - cs >= env.chunk && v.in_set(SET_ITEM_START, cl) {
            batch.push([cs, p, par, ENTRY_ITEMS]);
            cs = p;
            any = true;
        }
        if is_open_c(cl) {
            prev_sep = cl == c::LBRACE as u32;
            p = v.tm(p).wrapping_add(1);
        } else {
            prev_sep = cl == c::SEMI as u32;
            p += glue(cl);
        }
    }
    if !any {
        return Split::Fall;
    }
    batch.push([cs, end, par, ENTRY_ITEMS]);
    if env.queue.push_batch(batch) { Split::Jump(end) } else { Split::Fail }
}

/// Result of a scan that found no consistent cut (`SPLIT_ABORT` in the shader).
const ABORT: u32 = u32::MAX;

/// `OP_SPLITBODY`, kind `a`: 0 statements, 1 expressions, 2 match arms, 3 struct fields, 4 the rest of an `if` chain.
pub fn split_body(env: &Env, batch: &mut Vec<[u32; 4]>, a: u16, pos: u32, end: u32, par: u32, ctx: u32) -> Split {
    let v = env.v;
    batch.clear();
    let decision = if a == 4 {
        let (chain_end, cuts) = scan_else_chain(&v, pos, end, par, env.chunk, batch);
        if chain_end.wrapping_sub(pos) < env.split_big || cuts == 0 { None } else { Some(chain_end) }
    } else {
        if end.wrapping_sub(pos) < env.split_big {
            return Split::Fall;
        }
        let n = scan_cuts(&v, a as u32, pos, end, par, env.chunk, batch);
        if n == 0 || n == ABORT {
            // A nested block without safe cuts still becomes a unit of its own (the unit's own block does not).
            if a == 0 && ctx & CTX_TOP as u32 == 0 {
                batch.clear();
                batch.push([pos, end, par, ENTRY_STMTS]);
                return if env.queue.push_batch(batch) { Split::Jump(end) } else { Split::Fail };
            }
            None
        } else {
            Some(end)
        }
    };
    match decision {
        None => Split::Fall,
        Some(to) => {
            if env.queue.push_batch(batch) {
                Split::Jump(to)
            } else {
                Split::Fail
            }
        }
    }
}

/// Whether a 2015 `dyn` followed by class `n` starts a trait object (`program::dyn_2015_bound_classes`).
fn dyn_2015_bound(v: &View, n: u32) -> bool {
    v.in_set(SET_PATHSEG, n) || [c::LIFETIME, c::QUESTION, c::KW_FOR, c::LPAREN].contains(&(n as u8))
}

/// Skips the type after `as` starting at `p` (only as much as can hide a comma: `Vec<A, B>`, `fn(A, B)`), returns its
/// end.
fn skip_cast_type(v: &View, mut p: u32, end: u32) -> u32 {
    loop {
        // The shader recurses after `-> ` of a `fn` type; that call is in tail position, so it is a loop here.
        while matches!(v.at(p, end) as u8, c::AMP | c::STAR | c::KW_MUT | c::KW_CONST | c::LIFETIME | c::KW_DYN)
            || (v.at(p, end) == c::DYN_2015 as u32 && dyn_2015_bound(v, v.at(p + 1, end)))
        {
            p += 1;
        }
        let cl = v.at(p, end);
        if cl == c::KW_FN as u32 {
            p += 1;
            if v.at(p, end) == c::LPAREN as u32 {
                p = v.tm(p).wrapping_add(1);
            }
            if v.at(p, end) == c::ARROW as u32 {
                p += 2;
                continue;
            }
            return p;
        }
        if cl == c::LPAREN as u32 || cl == c::LBRACK as u32 {
            return v.tm(p).wrapping_add(1);
        }
        if !v.in_set(SET_PATHSEG, cl) {
            return p;
        }
        p += 1;
        loop {
            let n = v.at(p, end);
            if n == c::LT as u32 {
                p = v.skip_angles(p, end);
                continue;
            }
            if n == c::COLONCOLON as u32 {
                let c2 = v.at(p + 2, end);
                if c2 == c::LT as u32 {
                    p = v.skip_angles(p + 2, end);
                    continue;
                }
                if v.in_set(SET_PATHSEG, c2) {
                    p += 3;
                    continue;
                }
            }
            return p;
        }
    }
}

/// Tokens after which a `|` is a binary operator and a `<` a comparison: ends of operands.
fn ends_operand(cl: u32) -> bool {
    (c::LIT_INT as u32..=c::LIT_OTHER as u32).contains(&cl)
        || matches!(
            cl as u8,
            c::IDENT
                | c::RPAREN
                | c::RBRACK
                | c::RBRACE
                | c::QUESTION
                | c::KW_TRUE
                | c::KW_FALSE
                | c::KW_SELF_LOWER
                | c::KW_SELF_UPPER
                | c::KW_AWAIT
                | c::UNDERSCORE
                | c::KW_CRATE
                | c::KW_SUPER
                | c::MACRO_RULES
                | c::RAW
                | c::UNION
                | c::SAFE
                | c::AUTO
                | c::DEFAULT
                | c::BUILTIN
                | c::DYN_2015
                | c::REUSE
                | c::PIN
        )
}

/// Advances over one expression-level item at depth 0 while looking for a separator: groups, turbofish, casts,
/// closure parameter lists and qualified paths are consumed whole so a comma inside them is never taken as a
/// separator. `prev_op`: the previous item ended an operand.
fn scan_expr_item(v: &View, p: u32, end: u32, prev_op: &mut bool) -> u32 {
    let cl = v.cls(p);
    if is_open_c(cl) {
        *prev_op = true;
        return v.tm(p).wrapping_add(1);
    }
    if cl == c::HASH as u32 && v.at(p + 1, end) == c::LBRACK as u32 {
        *prev_op = false;
        return v.tm(p + 1).wrapping_add(1);
    }
    if cl == c::COLONCOLON as u32 && v.at(p + 2, end) == c::LT as u32 {
        *prev_op = true;
        return v.skip_angles(p + 2, end);
    }
    if cl == c::KW_AS as u32 {
        *prev_op = true;
        return skip_cast_type(v, p + 1, end);
    }
    if cl == c::PIPE as u32 && !*prev_op {
        // Closure parameters: skip to the closing `|`, then a return type (`-> Result<A, B>` hides a comma).
        let mut q = p + 1;
        if v.at(q, end) != c::PIPE as u32 {
            while q < end {
                let d = v.cls(q);
                if d == c::PIPE as u32 {
                    break;
                }
                q = if is_open_c(d) { v.tm(q).wrapping_add(1) } else { q + glue(d) };
            }
        }
        q += 1;
        if v.at(q, end) == c::ARROW as u32 {
            q = skip_cast_type(v, q + 2, end);
        }
        *prev_op = false;
        return q;
    }
    if cl == c::LT as u32 && !*prev_op {
        *prev_op = false;
        return v.skip_angles(p, end);
    }
    *prev_op = ends_operand(cl);
    p + glue(cl)
}

/// Cuts of a statement list (kind 0: after a depth-0 `;`, or after a `{..}` group followed by a token that can only
/// start a statement), comma separated expressions (1), match arms (2) or struct literal fields (3). Pushes the chunks
/// to `batch` and returns the number of cuts, or `ABORT`.
fn scan_cuts(v: &View, kind: u32, pos: u32, end: u32, par: u32, chunk: u32, batch: &mut Vec<[u32; 4]>) -> u32 {
    let entry = ENTRY_STMTS + kind;
    let (mut cs, mut p, mut cuts) = (pos, pos, 0u32);
    let (mut prev_op, mut in_pattern) = (false, true);
    while p < end {
        let cl = v.cls(p);
        let pn;
        let mut cut = false;
        if kind == 0 {
            if is_open_c(cl) {
                pn = v.tm(p).wrapping_add(1);
                if cl == c::LBRACE as u32 {
                    cut = v.in_set(SET_STMT_AFTER_BRACE, v.at(pn, end));
                }
            } else {
                pn = p + glue(cl);
                cut = cl == c::SEMI as u32;
            }
        } else if kind == 2 && in_pattern {
            // Pattern and guard: nothing in them can contain a depth-0 `=>`.
            if cl == c::FATARROW as u32 {
                let mut next = p + 2;
                if v.at(next, end) == c::LBRACE as u32 {
                    let after = v.tm(next).wrapping_add(1);
                    let ca = v.at(after, end);
                    if ca == c::DOT as u32 || ca == c::QUESTION as u32 {
                        in_pattern = false;
                        prev_op = false;
                    } else {
                        next = if ca == c::COMMA as u32 { after + 1 } else { after };
                        cut = true;
                    }
                } else {
                    in_pattern = false;
                    prev_op = false;
                }
                pn = next;
            } else {
                pn = if is_open_c(cl) { v.tm(p).wrapping_add(1) } else { p + glue(cl) };
            }
        } else if cl == c::COMMA as u32 {
            pn = p + 1;
            cut = true;
            prev_op = false;
            if kind == 2 {
                in_pattern = true;
            }
        } else if kind == 2 && cl == c::FATARROW as u32 {
            return ABORT; // the previous body had no comma
        } else {
            pn = scan_expr_item(v, p, end, &mut prev_op);
        }
        p = pn;
        if cut && p < end && p - cs >= chunk {
            cuts += 1;
            batch.push([cs, p, par, entry]);
            cs = p;
        }
    }
    if cuts != 0 {
        batch.push([cs, end, par, entry]);
    }
    cuts
}

/// The rest of an `if` chain starting at the `else` at `pos`: `(end of the chain, cuts)`; the end is `pos` itself if
/// the chain cannot be found for sure (a condition containing a block-like token could hide the block's `{`). The
/// branches (each starts at `else`) are pushed to `batch` as chunks of about `chunk` tokens.
fn scan_else_chain(v: &View, pos: u32, end: u32, par: u32, chunk: u32, batch: &mut Vec<[u32; 4]>) -> (u32, u32) {
    let (mut p, mut cs, mut cuts) = (pos, pos, 0u32);
    while v.at(p, end) == c::KW_ELSE as u32 {
        let mut q = p + 1;
        if v.at(q, end) == c::KW_IF as u32 {
            q += 1;
            // The condition runs up to the first depth-0 `{` after an operand; `let <pat> =` skips its pattern
            // (which may contain struct `{..}` patterns) up to `=`, and a `{..}` not after an operand (a bare block
            // expression or `mac! {..}`) is part of the condition.
            let mut prev = c::KW_IF as u32;
            loop {
                let cl = v.at(q, end);
                if cl == c::KW_LET as u32 {
                    q += 1;
                    loop {
                        let pc = v.at(q, end);
                        if pc == c::EQ as u32 {
                            prev = c::EQ as u32;
                            q += 1;
                            break;
                        }
                        if pc == c::EOF as u32 || pc == c::SEMI as u32 || pc == c::KW_ELSE as u32 || is_close_c(pc) {
                            return (pos, cuts);
                        }
                        if is_open_c(pc) {
                            let m = v.tm(q);
                            if m >= end || m <= q {
                                return (pos, cuts);
                            }
                            q = m + 1;
                        } else {
                            q += glue(pc);
                        }
                    }
                    continue;
                }
                if cl == c::LBRACE as u32 {
                    let cond_brace = matches!(prev as u8, c::KW_IF | c::BANG | c::AMP | c::PIPE | c::EQ);
                    if cond_brace {
                        let m = v.tm(q);
                        if m >= end || m <= q {
                            return (pos, cuts);
                        }
                        if v.at(m + 1, end) != c::KW_ELSE as u32 {
                            prev = c::RPAREN as u32;
                            q = m + 1;
                            continue;
                        }
                    }
                    break;
                }
                let block_like = matches!(
                    cl as u8,
                    c::EOF
                        | c::SEMI
                        | c::KW_UNSAFE
                        | c::KW_CONST
                        | c::KW_ASYNC
                        | c::KW_TRY
                        | c::KW_MATCH
                        | c::KW_LOOP
                        | c::KW_WHILE
                        | c::KW_FOR
                        | c::KW_IF
                        | c::LIFETIME
                        | c::KW_GEN
                );
                if block_like || is_close_c(cl) {
                    return (pos, cuts);
                }
                if is_open_c(cl) {
                    let m = v.tm(q);
                    if m >= end || m <= q {
                        return (pos, cuts);
                    }
                    prev = c::RPAREN as u32;
                    q = m + 1;
                } else {
                    prev = cl;
                    q += glue(cl);
                }
            }
        } else if v.at(q, end) != c::LBRACE as u32 {
            return (pos, cuts);
        }
        let m = v.tm(q);
        if m >= end || m <= q {
            return (pos, cuts);
        }
        let after = m + 1; // end of this branch
        let more = v.at(after, end) == c::KW_ELSE as u32;
        if more && after - cs >= chunk {
            cuts += 1;
            batch.push([cs, after, par, ENTRY_ELSE]);
            cs = after;
        }
        p = after;
    }
    if cuts != 0 {
        batch.push([cs, p, par, ENTRY_ELSE]);
    }
    (p, cuts)
}
