//! The matcher interpreter: runs the NFA of one arm over the arguments of an invocation, in lockstep like rustc's
//! macro parser (all threads see the same glued token; a fragment is parsed only when it is the one thing to do).
//!
//! The result is a persistent log: every thread carries a link into a shared array of events (`ITER`: a
//! repetition iteration started; `FRAG`: a fragment was captured), so forking a thread copies one word. The
//! winning thread's chain is the match. Capacities (threads, log) are explicit: overflow is a status code, never
//! silent truncation. `shaders/match.metal` is a line-by-line port.

use crate::frag::{self, Rec};
use crate::isa::*;
use crate::program::Program;
use crate::tok::*;
use concorde_lex::sym::UNDERSCORE;

/// Capacity of the closure stack (pairs); overflow is reported as `MS_OVER_THREADS`.
pub const STK_CAP: usize = 128;

#[derive(Clone, Copy, Debug)]
pub struct MatchCaps {
    pub threads: usize,
    pub log: usize,
}

impl Default for MatchCaps {
    fn default() -> Self {
        MatchCaps { threads: 32, log: 1 << 16 }
    }
}

pub struct MatchScratch {
    pub caps: MatchCaps,
    cur: Vec<(u32, u32)>,
    nxt: Vec<(u32, u32)>,
    stk: Vec<(u32, u32)>,
    stamp: Vec<u32>,
    epoch: u32,
    pub log: Vec<[u32; 4]>,
}

impl MatchScratch {
    pub fn new(caps: MatchCaps) -> Self {
        MatchScratch { caps, cur: vec![], nxt: vec![], stk: vec![], stamp: vec![0; ARM_MAX_PC], epoch: 0, log: vec![] }
    }

    /// Zero-allocation placeholder for temporarily swapping a live `MatchScratch` out and back.
    #[inline]
    pub(crate) fn empty() -> Self {
        MatchScratch {
            caps: MatchCaps::default(),
            cur: Vec::new(),
            nxt: Vec::new(),
            stk: Vec::new(),
            stamp: Vec::new(),
            epoch: 0,
            log: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatchOut {
    pub status: u32,
    /// Last event of the winning thread (`LOG_NIL` for none).
    pub head: u32,
}

fn fail(status: u32) -> MatchOut {
    MatchOut { status, head: LOG_NIL }
}

#[inline]
fn push_log(s: &mut MatchScratch, prev: u32, tag: u32, id: u32, lo: u32, hi: u32) -> Option<u32> {
    if s.log.len() >= s.caps.log {
        return None;
    }
    s.log.push([prev, tag << 24 | id, lo, hi]);
    Some(s.log.len() as u32 - 1)
}

/// Adds the epsilon closure of `(pc, link)` to `s.nxt` (or `s.cur` when `into_cur`).
#[inline]
fn closure(prog: &Program, s: &mut MatchScratch, base: u32, mut pc: u32, mut link: u32, into_cur: bool) -> u32 {
    // Stackless fast path for non-epsilon ops and `M_JMP` / `M_ITER` chains (hits every `$(...)*` iteration):
    // only falls through to `s.stk` when an actual `M_SPLIT` forks threads.
    loop {
        let ix = pc.wrapping_sub(base) as usize;
        if ix >= ARM_MAX_PC {
            return MS_BAD_PROGRAM;
        }
        if s.stamp[ix] == s.epoch {
            return MS_OK;
        }
        s.stamp[ix] = s.epoch;
        let i = prog.code[pc as usize];
        match op(&i) {
            M_JMP => pc = i[1],
            M_ITER => match push_log(s, link, EV_ITER, i[1], 0, 0) {
                Some(l) => {
                    pc += 1;
                    link = l;
                }
                None => return MS_OVER_LOG,
            },
            M_SPLIT => {
                s.stk.clear();
                s.stk.push((i[2], link));
                s.stk.push((i[1], link));
                break;
            }
            _ => {
                let list = if into_cur { &mut s.cur } else { &mut s.nxt };
                if list.len() >= s.caps.threads {
                    return MS_OVER_THREADS;
                }
                list.push((pc, link));
                return MS_OK;
            }
        }
    }
    while let Some((pc, link)) = s.stk.pop() {
        let ix = pc.wrapping_sub(base) as usize;
        if ix >= ARM_MAX_PC {
            return MS_BAD_PROGRAM;
        }
        if s.stamp[ix] == s.epoch {
            continue;
        }
        s.stamp[ix] = s.epoch;
        let i = prog.code[pc as usize];
        match op(&i) {
            M_JMP => s.stk.push((i[1], link)),
            M_SPLIT => {
                if s.stk.len() + 2 > STK_CAP {
                    return MS_OVER_THREADS;
                }
                s.stk.push((i[2], link));
                s.stk.push((i[1], link));
            }
            M_ITER => match push_log(s, link, EV_ITER, i[1], 0, 0) {
                Some(l) => s.stk.push((pc + 1, l)),
                None => return MS_OVER_LOG,
            },
            _ => {
                let list = if into_cur { &mut s.cur } else { &mut s.nxt };
                if list.len() >= s.caps.threads {
                    return MS_OVER_THREADS;
                }
                list.push((pc, link));
            }
        }
    }
    MS_OK
}

/// `def` holds the macro's definition (a literal of the matcher is compared with its token there); `t` the arguments.
#[inline]
fn token_matches(prog: &Program, i: &Ins, t: &Toks, def: &Toks, src: &Source, pos: usize, g: usize) -> bool {
    let k = t.kind[pos];
    match op(i) {
        M_TOKI => k == kind::IDENT && t.aux[pos] == i[1] && ((t.flags[pos] & F_RAW != 0) as u32 == i[2]),
        M_TOKLT => k == kind::LIFETIME && t.aux[pos] == i[1],
        M_TOKL => {
            let d = i[1] as usize;
            k == def.kind[d] && src.text(t.lo[pos], t.hi[pos]) == src.text(def.lo[d], def.hi[d])
        }
        M_TOKP => {
            k == kind::PUNCT
                && t.aux[pos] == i[1]
                && g == i[2] as usize
                && (g < 2 || t.aux[pos + 1] == (i[3] & 0xFF))
                && (g < 3 || t.aux[pos + 2] == (i[3] >> 8 & 0xFF))
        }
        M_OPEN => k == kind::OPEN_PAREN + 2 * i[1] as u8 && t.flags[pos] & F_INVIS == 0,
        M_CLOSE => k == kind::CLOSE_PAREN + 2 * i[1] as u8 && t.flags[pos] & F_INVIS == 0,
        _ => {
            let _ = prog;
            false
        }
    }
}

/// Matches arm `arm` against tokens `lo..hi`.
pub fn match_arm(
    prog: &Program,
    arm: u32,
    t: &Toks,
    src: &Source,
    lo: usize,
    hi: usize,
    s: &mut MatchScratch,
) -> MatchOut {
    match_arm_in(prog, arm, t, t, src, lo, hi, s)
}

/// `match_arm` with the arguments in `t` and the macro's definition in `def` (a nested call's arguments in a scratch
/// buffer: `driver/dfs.rs`).
#[allow(clippy::too_many_arguments)]
pub fn match_arm_in(
    prog: &Program,
    arm: u32,
    t: &Toks,
    def: &Toks,
    src: &Source,
    lo: usize,
    hi: usize,
    s: &mut MatchScratch,
) -> MatchOut {
    if s.caps.threads == 0 {
        return fail(MS_OVER_THREADS);
    }
    let base = prog.arms[arm as usize][0];
    let mut pos = lo;
    // Doc comments are stripped before expansion: skip any leading ones once before inspecting the arm's first op.
    while pos < hi && t.kind[pos] == kind::DOC {
        pos += 1;
    }
    // Instant first-token reject before mutating `MatchScratch` (`s.log`, `s.cur`, `s.epoch`, `s.stamp`): eliminates
    // scratch churn on non-matching arms of multi-arm `macro_rules!` (`all_tuples!`, `glam`, `serde`, `bytemuck`).
    let i0 = prog.code[base as usize];
    let op0 = op(&i0);
    match op0 {
        M_END => {
            return if pos == hi { MatchOut { status: MS_OK, head: LOG_NIL } } else { fail(MS_FAIL) };
        }
        M_TOKI => {
            if pos == hi
                || t.kind[pos] != kind::IDENT
                || t.aux[pos] != i0[1]
                || ((t.flags[pos] & F_RAW != 0) as u32 != i0[2])
            {
                return fail(MS_FAIL);
            }
        }
        M_TOKLT => {
            if pos == hi || t.kind[pos] != kind::LIFETIME || t.aux[pos] != i0[1] {
                return fail(MS_FAIL);
            }
        }
        M_TOKL => {
            let d = i0[1] as usize;
            if pos == hi
                || t.kind[pos] != def.kind[d]
                || src.text(t.lo[pos], t.hi[pos]) != src.text(def.lo[d], def.hi[d])
            {
                return fail(MS_FAIL);
            }
        }
        M_OPEN => {
            if pos == hi || t.kind[pos] != kind::OPEN_PAREN + 2 * i0[1] as u8 || t.flags[pos] & F_INVIS != 0 {
                return fail(MS_FAIL);
            }
        }
        M_CLOSE => {
            if pos == hi || t.kind[pos] != kind::CLOSE_PAREN + 2 * i0[1] as u8 || t.flags[pos] & F_INVIS != 0 {
                return fail(MS_FAIL);
            }
        }
        M_TOKP => {
            if pos == hi || t.kind[pos] != kind::PUNCT || t.aux[pos] != i0[1] {
                return fail(MS_FAIL);
            }
        }
        M_FRAG => match i0[2] {
            FK_IDENT if pos == hi || t.kind[pos] != kind::IDENT || t.aux[pos] == UNDERSCORE => {
                return fail(MS_FAIL);
            }
            FK_LIFETIME if pos == hi || t.kind[pos] != kind::LIFETIME => return fail(MS_FAIL),
            FK_BLOCK if pos == hi || t.kind[pos] != kind::OPEN_BRACE => return fail(MS_FAIL),
            FK_TT if pos == hi || kind::is_close(t.kind[pos]) => return fail(MS_FAIL),
            _ => {}
        },
        _ => {}
    }
    s.log.clear();
    s.cur.clear();
    if s.epoch > 1 << 30 {
        s.stamp.fill(0);
        s.epoch = 0;
    }
    if !matches!(op0, M_JMP | M_SPLIT | M_ITER) {
        s.cur.push((base, LOG_NIL));
    } else {
        s.epoch += 1;
        let st = closure(prog, s, base, base, LOG_NIL, true);
        if st != MS_OK {
            return fail(st);
        }
    }
    let rec = Rec { v: t.view(), end: hi };
    loop {
        // Doc comments are stripped before expansion: the matcher does not see them.
        while pos < hi && t.kind[pos] == kind::DOC {
            pos += 1;
        }
        let at_end = pos == hi;
        // Fast path for the ~85-90% of matcher steps with a single active thread: skips `s.nxt` clear/swap,
        // `s.stamp` writes, unnecessary `s.epoch` increments, and non-punct `glue_len` calls.
        if s.cur.len() == 1 {
            let (pc, link) = s.cur[0];
            let i = prog.code[pc as usize];
            let opc = op(&i);
            if at_end {
                return match opc {
                    M_END => MatchOut { status: MS_OK, head: link },
                    M_FRAG | M_TOKI | M_TOKL | M_TOKLT | M_TOKP | M_OPEN | M_CLOSE => fail(MS_FAIL),
                    _ => fail(MS_BAD_PROGRAM),
                };
            }
            let (next_pc, next_link, next_pos) = match opc {
                M_END => return fail(MS_FAIL),
                M_FRAG => {
                    let e = match i[2] {
                        FK_IDENT => {
                            if t.kind[pos] != kind::IDENT || t.aux[pos] == UNDERSCORE {
                                return fail(MS_FAIL);
                            }
                            pos as u32 + 1
                        }
                        FK_LIFETIME => {
                            if t.kind[pos] != kind::LIFETIME {
                                return fail(MS_FAIL);
                            }
                            pos as u32 + 1
                        }
                        FK_BLOCK => {
                            if t.kind[pos] != kind::OPEN_BRACE {
                                return fail(MS_FAIL);
                            }
                            rec.after_group(pos)
                        }
                        FK_TT => {
                            let k = t.kind[pos];
                            if kind::is_close(k) {
                                return fail(MS_FAIL);
                            }
                            if kind::is_open(k) {
                                rec.after_group(pos)
                            } else if k == kind::PUNCT && t.flags[pos] & F_JOINT != 0 {
                                (pos + glue_len(&rec.v, pos, hi)) as u32
                            } else {
                                pos as u32 + 1
                            }
                        }
                        fk => {
                            if !frag::may_begin(fk, &rec, pos) {
                                return fail(MS_FAIL);
                            }
                            frag::recognize(fk, &rec, pos)
                        }
                    };
                    if e == NONE {
                        return fail(MS_FAIL);
                    }
                    let Some(l) = push_log(s, link, EV_FRAG, i[1], pos as u32, e) else {
                        return fail(MS_OVER_LOG);
                    };
                    (pc + 1, l, e as usize)
                }
                M_TOKI | M_TOKL | M_TOKLT | M_TOKP | M_OPEN | M_CLOSE => {
                    let g = if (opc == M_TOKP || opc == M_TOKL)
                        && t.kind[pos] == kind::PUNCT
                        && t.flags[pos] & F_JOINT != 0
                    {
                        glue_len(&rec.v, pos, hi)
                    } else {
                        1
                    };
                    if !token_matches(prog, &i, t, def, src, pos, g) {
                        return fail(MS_FAIL);
                    }
                    (pc + 1, link, pos + g)
                }
                _ => return fail(MS_BAD_PROGRAM),
            };
            let mut cur_pc = next_pc;
            let mut cur_link = next_link;
            let mut hops = 0u32;
            let mut saw_iter = false;
            loop {
                let ix = cur_pc.wrapping_sub(base) as usize;
                if ix >= ARM_MAX_PC {
                    return fail(MS_BAD_PROGRAM);
                }
                let ni = prog.code[cur_pc as usize];
                match op(&ni) {
                    M_JMP if hops < 8 => {
                        cur_pc = ni[1];
                        hops += 1;
                    }
                    M_ITER if !saw_iter && hops < 8 => match push_log(s, cur_link, EV_ITER, ni[1], 0, 0) {
                        Some(l) => {
                            cur_pc += 1;
                            cur_link = l;
                            hops += 1;
                            saw_iter = true;
                        }
                        None => return fail(MS_OVER_LOG),
                    },
                    M_JMP | M_SPLIT | M_ITER => {
                        s.cur.clear();
                        s.epoch += 1;
                        let st = closure(prog, s, base, cur_pc, cur_link, true);
                        if st != MS_OK {
                            return fail(st);
                        }
                        break;
                    }
                    _ => {
                        // `s.cur` already holds 1 thread (`s.caps.threads >= 1`); every future `closure` call bumps
                        // `s.epoch` first, so updating `s.cur[0]` directly without touching `s.stamp` is equivalent.
                        s.cur[0] = (cur_pc, cur_link);
                        break;
                    }
                }
            }
            pos = next_pos;
            continue;
        }
        let g = if at_end {
            0
        } else if t.kind[pos] == kind::PUNCT && t.flags[pos] & F_JOINT != 0 {
            glue_len(&rec.v, pos, hi)
        } else {
            1
        };
        s.nxt.clear();
        s.epoch += 1;
        let (mut n_bb, mut bb, mut n_eof, mut eof_link) = (0u32, (0u32, 0u32), 0u32, LOG_NIL);
        for ti in 0..s.cur.len() {
            let (pc, link) = s.cur[ti];
            let i = prog.code[pc as usize];
            match op(&i) {
                M_END => {
                    if at_end {
                        n_eof += 1;
                        if n_eof == 1 {
                            eof_link = link;
                        }
                    }
                }
                M_FRAG => {
                    if !at_end && frag::may_begin(i[2], &rec, pos) {
                        n_bb += 1;
                        if n_bb == 1 {
                            bb = (pc, link);
                        }
                    }
                }
                M_TOKI | M_TOKL | M_TOKLT | M_TOKP | M_OPEN | M_CLOSE => {
                    if !at_end && token_matches(prog, &i, t, def, src, pos, g) {
                        let st = closure(prog, s, base, pc + 1, link, false);
                        if st != MS_OK {
                            return fail(st);
                        }
                    }
                }
                _ => return fail(MS_BAD_PROGRAM),
            }
        }
        if at_end {
            return match n_eof {
                0 => fail(MS_FAIL),
                1 => MatchOut { status: MS_OK, head: eof_link },
                _ => fail(MS_AMBIG),
            };
        }
        if n_bb > 1 || (n_bb == 1 && !s.nxt.is_empty()) {
            return fail(MS_AMBIG);
        }
        if n_bb == 0 {
            if s.nxt.is_empty() {
                return fail(MS_FAIL);
            }
            std::mem::swap(&mut s.cur, &mut s.nxt);
            pos += g;
            continue;
        }
        let i = prog.code[bb.0 as usize];
        let e = frag::recognize(i[2], &rec, pos);
        if e == NONE {
            return fail(MS_FAIL);
        }
        let Some(l) = push_log(s, bb.1, EV_FRAG, i[1], pos as u32, e) else { return fail(MS_OVER_LOG) };
        s.cur.clear();
        s.epoch += 1;
        let st = closure(prog, s, base, bb.0 + 1, l, true);
        if st != MS_OK {
            return fail(st);
        }
        pos = e as usize;
    }
}
