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
fn closure(prog: &Program, s: &mut MatchScratch, base: u32, pc: u32, link: u32, into_cur: bool) -> u32 {
    // Fast path for non-epsilon instructions (common deterministic token-by-token matching): skip `s.stk` completely.
    let ix0 = pc.wrapping_sub(base) as usize;
    if ix0 >= ARM_MAX_PC {
        return MS_BAD_PROGRAM;
    }
    if s.stamp[ix0] == s.epoch {
        return MS_OK;
    }
    let i0 = prog.code[pc as usize];
    let op0 = op(&i0);
    if !matches!(op0, M_JMP | M_SPLIT | M_ITER) {
        s.stamp[ix0] = s.epoch;
        let list = if into_cur { &mut s.cur } else { &mut s.nxt };
        if list.len() >= s.caps.threads {
            return MS_OVER_THREADS;
        }
        list.push((pc, link));
        return MS_OK;
    }
    s.stk.clear();
    s.stk.push((pc, link));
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
    let base = prog.arms[arm as usize][0];
    s.log.clear();
    s.cur.clear();
    if s.epoch > 1 << 30 {
        s.stamp.fill(0);
        s.epoch = 0;
    }
    s.epoch += 1;
    let st = closure(prog, s, base, base, LOG_NIL, true);
    if st != MS_OK {
        return fail(st);
    }
    let rec = Rec { v: t.view(), end: hi };
    let mut pos = lo;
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
                    if !frag::may_begin(i[2], &rec, pos) {
                        return fail(MS_FAIL);
                    }
                    let e = frag::recognize(i[2], &rec, pos);
                    if e == NONE {
                        return fail(MS_FAIL);
                    }
                    let Some(l) = push_log(s, link, EV_FRAG, i[1], pos as u32, e) else {
                        return fail(MS_OVER_LOG);
                    };
                    (pc + 1, l, e as usize)
                }
                M_TOKI | M_TOKL | M_TOKLT | M_TOKP | M_OPEN | M_CLOSE => {
                    let g = if opc == M_TOKP || (opc == M_TOKL && t.kind[pos] == kind::PUNCT) {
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
            let ix = next_pc.wrapping_sub(base) as usize;
            if ix >= ARM_MAX_PC {
                return fail(MS_BAD_PROGRAM);
            }
            if !matches!(op(&prog.code[next_pc as usize]), M_JMP | M_SPLIT | M_ITER) {
                // `s.cur` already holds 1 thread (`s.caps.threads >= 1`); every future `closure` call bumps `s.epoch`
                // first, so updating `s.cur[0]` directly without touching `s.stamp` is equivalent.
                s.cur[0] = (next_pc, next_link);
            } else {
                s.cur.clear();
                s.epoch += 1;
                let st = closure(prog, s, base, next_pc, next_link, true);
                if st != MS_OK {
                    return fail(st);
                }
            }
            pos = next_pos;
            continue;
        }
        let g = if at_end { 0 } else { glue_len(&rec.v, pos, hi) };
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
