//! The CPU interpreter of the grammar bytecode: `syn_parse` of `shaders/parse.metal`, instruction for instruction.
//!
//! Every opcode below is a port of the shader's `case` with the same `u32` wrapping arithmetic, the same checks in
//! the same order, the same fuel budget and the same error codes, so a unit produces the same records, node counts,
//! error and step count here as on the GPU. The match over [`Op`] is exhaustive on purpose (see `isa.rs`).
//!
//! Records go to the pool in creation order and each adds one to the count of nodes starting at its first token (the
//! GPU counts in a separate pass; the counts are the same). Arena positions come later (`phases::relocate`).

use super::env::{Env, UnitResult};
use super::look::{glue, is_open_c};
use super::native::{K_E_CAST, K_E_RANGE};
use super::records::{BLK, Worker};
use super::split::{Split, split_body, split_items};
use super::trees::NONE;
use crate::ast::{F_GLOBAL, PATH_SEG};
use crate::classes as c;
use crate::isa::*;
use std::sync::atomic::Ordering;

/// Runs one unit to completion. With `PROF`, counts every executed instruction per pc in `w.pc_counts`.
/// With `SINGLE`, the unit exclusively owns its token range `[pos, end)` and all records it writes (no concurrent
/// workers touch its `counts` slice or its open `par` records), replacing atomic RMWs with plain loads/stores.
pub fn run_unit<const PROF: bool, const SINGLE: bool>(env: &Env, w: &mut Worker, desc: [u32; 4]) -> UnitResult {
    let v = env.v;
    let prog = env.prog;
    let words = &prog.words[..];
    let word_mask = prog.word_mask;
    let aux = env.aux;
    let counts = env.counts;
    let cap = env.stack_cap;
    let stk = &mut w.stack[..cap as usize];
    let recs = env.recs.raw();
    let [mut pos, mut end, mut par, w3] = desc;
    let n_tokens = v.n();
    assert!(aux.len() >= n_tokens as usize);
    assert!(counts.len() >= n_tokens as usize);
    end = end.min(n_tokens);
    let mut pc = prog.entry_pc[(w3 & 0xFF) as usize];
    let (mut sp, mut fp, mut maxsp) = (0u32, NONE, 0u32);
    let (mut lastrec, mut lasttok, mut ctx, mut blkpos) = (NONE, 0u32, 0u32, NONE);
    let (mut cbase, mut cleft) = (w.cur.next, w.cur.left);
    let (mut fail, mut fail_pos) = (0u32, 0u32);
    let fuel0 = if env.uncapped_fuel {
        crate::isa::unit_fuel_uncapped(end.wrapping_sub(pos))
    } else {
        crate::isa::unit_fuel(end.wrapping_sub(pos))
    };
    let mut fuel = fuel0;
    // Record accesses: a worker writes only records of blocks it allocated, plus words of its unit's owner record
    // (atomically); nothing reads records before the relocation barrier.
    'run: loop {
        macro_rules! fail {
            ($code:expr) => {{
                fail = $code;
                fail_pos = pos;
                break 'run;
            }};
        }
        // Allocates a record and writes it: `[head, parent record, first token, end token, payload]`.
        macro_rules! new_rec {
            ($head:expr, $pref:expr, $tok:expr, $thi:expr, $pay:expr) => {{
                if cleft == 0 {
                    match env.recs.alloc_block() {
                        Some(b) => {
                            cbase = b;
                            cleft = BLK;
                        }
                        None => fail!(ERR_POOL),
                    }
                }
                let r = cbase;
                cbase += 1;
                cleft -= 1;
                let tok: u32 = $tok;
                debug_assert!(tok < n_tokens);
                // SAFETY: see above; every caller verifies `tok < end <= n_tokens <= counts.len()`, and under `SINGLE`,
                // no other thread accesses `counts[tok]` before the barrier.
                unsafe { recs.set(r as usize, [$head, $pref, tok, $thi, $pay]) };
                if SINGLE {
                    // SAFETY: `SINGLE` guarantees exclusive access to `counts[tok]` and `tok < counts.len()`.
                    unsafe { *counts.get_unchecked(tok as usize).as_ptr() += 1 };
                } else {
                    // SAFETY: `tok < end <= n_tokens <= counts.len()` (asserted at entry of `run_unit`).
                    unsafe { counts.get_unchecked(tok as usize) }.fetch_add(1, Ordering::Relaxed);
                }
                r
            }};
        }
        // Pushes a node frame `[first token, parent record, counter, previous frame]` and makes `rec` current.
        // Callers checked `sp + 4 <= cap == stk.len()`.
        macro_rules! push_frame {
            ($tok:expr, $rec:expr) => {{
                let s = sp as usize;
                // SAFETY: `Open` and `wrap_rec!` verified `sp + 4 <= cap == stk.len()`.
                unsafe {
                    *stk.get_unchecked_mut(s) = $tok;
                    *stk.get_unchecked_mut(s + 1) = par;
                    *stk.get_unchecked_mut(s + 2) = 0;
                    *stk.get_unchecked_mut(s + 3) = fp;
                }
                fp = sp;
                sp += 4;
                par = $rec;
            }};
        }
        // Opens a node that adopts `lastrec` as its first child; `need` stack words must be free.
        macro_rules! wrap_rec {
            ($head:expr, $need:expr) => {{
                if lastrec == NONE {
                    fail!(ERR_WRAP)
                }
                if sp + $need > cap {
                    fail!(ERR_STACK)
                }
                maxsp = maxsp.max(sp + $need);
                let tok = lasttok;
                let rec = new_rec!($head, par, tok, pos, NONE);
                // SAFETY: `lastrec` is a record of this unit.
                unsafe { recs.set_word(lastrec as usize, 1, rec) };
                push_frame!(tok, rec);
            }};
        }
        // Word `k` of the innermost open node's record, atomic: a chunk unit's open node is its owner.
        macro_rules! owner_word {
            ($k:expr) => {
                // SAFETY: a record of this pass or the one before; every concurrent access goes through here.
                unsafe { recs.atomic_word(par as usize, $k) }
            };
        }
        macro_rules! ret {
            () => {{
                if sp == 0 {
                    break 'run;
                }
                sp -= 1;
                // SAFETY: `sp <= cap` is an invariant (every push checks it), so `sp - 1 < cap == stk.len()`.
                let w = unsafe { *stk.get_unchecked(sp as usize) };
                pc = w & 0xFFF;
                ctx = w >> 12;
            }};
        }
        let f = fuel;
        fuel = f.wrapping_sub(1);
        if f == 0 {
            fail!(ERR_FUEL | pc)
        }
        // SAFETY: `pc & word_mask` is in bounds, and decoding checked the opcode byte of every word (the padding is
        // `Err`), so the transmute produces a valid `Op`.
        let iw = unsafe { *words.get_unchecked(pc as usize & word_mask) };
        let op = unsafe { std::mem::transmute::<u8, Op>(iw as u8) };
        if PROF {
            w.pc_counts[pc as usize] += 1;
        }
        let (a, b, c3) = (((iw >> 8) & 0xFFF) as u16, ((iw >> 20) & 0xFFF) as u16, (iw >> 52) as u16);
        let t = ((iw >> 32) & 0xF_FFFF) as u32;
        match op {
            Op::Jmp => pc = t,
            Op::Call | Op::CallX => {
                if sp + 1 > cap {
                    fail!(ERR_STACK)
                }
                // SAFETY: `sp + 1 <= cap` was just checked, so `sp < cap == stk.len()`.
                unsafe { *stk.get_unchecked_mut(sp as usize) = (pc + 1) | ctx << 12 };
                sp += 1;
                pc = t;
                maxsp = maxsp.max(sp);
                if op == Op::CallX {
                    ctx = (ctx & !(b as u32)) | (a as u32 & b as u32);
                }
            }
            Op::Ret => ret!(),
            Op::Ctx => {
                ctx = (ctx & !(b as u32)) | (a as u32 & b as u32);
                pc += 1;
            }
            Op::BlkMark => {
                if a == 1 {
                    blkpos = NONE;
                } else if ctx & CTX_STMT as u32 != 0 && (a == 0 || ctx & CTX_ARM as u32 == 0) {
                    blkpos = pos;
                }
                pc += 1;
            }
            Op::If | Op::IfN => {
                let ok = v.cond(a, b, c3, pos, end);
                pc = if ok == (op == Op::If) { t } else { pc + 1 };
            }
            Op::Exp => {
                let c0 = v.at(pos, end);
                if !v.in_set(a, c0) {
                    fail!(pc)
                }
                pos = pos.wrapping_add(glue(c0));
                pc += 1;
            }
            Op::Adv => {
                pos = pos.wrapping_add(glue(v.at(pos, end)));
                pc += 1;
            }
            Op::Open => {
                if pos >= end {
                    fail!(ERR_EOF_NODE)
                }
                if sp + 4 > cap {
                    fail!(ERR_STACK)
                }
                maxsp = maxsp.max(sp + 4);
                let rec = new_rec!(a as u32, par, pos, pos, NONE);
                push_frame!(pos, rec);
                pc += 1;
            }
            Op::Wrap => {
                wrap_rec!(a as u32, 4);
                pc += 1;
            }
            Op::Close => {
                let rec = par;
                let f = fp as usize;
                debug_assert!(f + 4 <= stk.len());
                // SAFETY: `fp` was set by `push_frame!`, which verified `fp + 4 <= cap == stk.len()`.
                let (tok, next_par, next_fp) = unsafe {
                    (*stk.get_unchecked(f), *stk.get_unchecked(f + 1), *stk.get_unchecked(f + 3))
                };
                par = next_par;
                sp = fp;
                fp = next_fp;
                if pos <= tok {
                    fail!(ERR_EMPTY_NODE)
                }
                // SAFETY: see above.
                unsafe { recs.set_word(rec as usize, 3, pos) };
                lastrec = rec;
                lasttok = tok;
                pc += 1;
            }
            Op::Leaf | Op::LeafPos => {
                if pos >= end {
                    fail!(ERR_EOF_NODE)
                }
                let g = glue(v.cls(pos));
                // SAFETY: `pos < end <= n_tokens <= aux.len()`.
                let pay = if op == Op::Leaf { unsafe { *aux.get_unchecked(pos as usize) } } else { pos };
                let rec = new_rec!(a as u32, par, pos, pos + g, pay);
                lastrec = rec;
                lasttok = pos;
                pos += g;
                pc += 1;
            }
            Op::SetK => {
                if SINGLE {
                    // SAFETY: `SINGLE` guarantees exclusive access to `par`.
                    unsafe {
                        let cur = recs.word(par as usize, 0);
                        recs.set_word(par as usize, 0, (cur & 0xFFFF_0000) | a as u32);
                    }
                } else {
                    let h = owner_word!(0);
                    h.store((h.load(Ordering::Relaxed) & 0xFFFF_0000) | a as u32, Ordering::Relaxed);
                }
                pc += 1;
            }
            Op::Flag => {
                if SINGLE {
                    // SAFETY: `SINGLE` guarantees exclusive access to `par`.
                    unsafe {
                        let cur = recs.word(par as usize, 0);
                        recs.set_word(par as usize, 0, cur | (t << 16));
                    }
                } else {
                    owner_word!(0).fetch_or(t << 16, Ordering::Relaxed);
                }
                pc += 1;
            }
            Op::PayTok | Op::PayImm | Op::PayPos | Op::PayCnt => {
                let val = match op {
                    // SAFETY: `pos < end <= n_tokens <= aux.len()`.
                    Op::PayTok => if pos < end { unsafe { *aux.get_unchecked(pos as usize) } } else { NONE },
                    Op::PayImm => t,
                    Op::PayPos => pos.wrapping_sub(a as u32),
                    // SAFETY: `fp + 4 <= cap == stk.len()` for an open node frame.
                    _ => unsafe { *stk.get_unchecked(fp as usize + 2) },
                };
                if SINGLE {
                    // SAFETY: `SINGLE` guarantees exclusive access to `par`.
                    unsafe { recs.set_word(par as usize, 4, val) };
                } else {
                    owner_word!(4).store(val, Ordering::Relaxed);
                }
                pc += 1;
            }
            Op::CntInc => {
                // SAFETY: `fp + 4 <= cap == stk.len()` for an open node frame.
                unsafe {
                    let slot = stk.get_unchecked_mut(fp as usize + 2);
                    *slot = (*slot).wrapping_add(1);
                }
                pc += 1;
            }
            Op::SkipG => {
                if !is_open_c(v.at(pos, end)) {
                    fail!(ERR_SKIPG)
                }
                pos = v.tm(pos).wrapping_add(1);
                pc += 1;
            }
            Op::SkipX => {
                let p = v.skip_expr(pos, end, a, b & 1 != 0);
                if p == pos {
                    fail!(ERR_SKIPX)
                }
                pos = p;
                pc += 1;
            }
            Op::SkipSet => {
                pos = v.skip_set(pos, end, a);
                pc += 1;
            }
            Op::Enter => {
                if !is_open_c(v.at(pos, end)) {
                    fail!(ERR_ENTER)
                }
                if sp + 1 > cap {
                    fail!(ERR_STACK)
                }
                // SAFETY: `sp + 1 <= cap == stk.len()` was just checked.
                unsafe { *stk.get_unchecked_mut(sp as usize) = end };
                sp += 1;
                end = v.tm(pos).min(n_tokens);
                pos += 1;
                pc += 1;
            }
            Op::Exit => {
                if pos != end {
                    fail!(ERR_EXIT)
                }
                sp -= 1;
                // SAFETY: `sp < cap == stk.len()` (invariant `sp <= cap` before decrement).
                (pos, end, pc) = (pos + 1, unsafe { *stk.get_unchecked(sp as usize) }.min(n_tokens), pc + 1);
            }
            Op::ToEnd => {
                (pos, pc) = (end, pc + 1);
            }
            Op::Spawn => {
                if v.at(pos, end) != c::LBRACE as u32 {
                    fail!(pc)
                }
                let m = v.tm(pos);
                if m.wrapping_sub(pos) < env.split_min {
                    pc += 1;
                    continue;
                }
                if !env.queue.push([pos + 1, m, par, ENTRY_ITEMS]) {
                    fail!(ERR_QUEUE)
                }
                pos = m + 1;
                pc = t;
            }
            Op::Err => fail!(pc),
            Op::IfX => {
                let sub = Look::from_raw(a as u8).unwrap_or(Look::AfterPath);
                let ok = v.lookahead(sub, b, pos, end, ctx, blkpos);
                pc = if ok != (c3 & 1 != 0) { t } else { pc + 1 };
            }
            Op::SplitIf | Op::SplitBody => {
                let sp_res = if op == Op::SplitIf {
                    split_items(env, &mut w.batch, pos, end, par)
                } else {
                    split_body(env, &mut w.batch, a, pos, end, par, ctx)
                };
                match sp_res {
                    Split::Fall => pc += 1,
                    Split::Jump(to) => {
                        pos = to;
                        pc = t;
                    }
                    Split::Fail => fail!(ERR_QUEUE),
                }
            }
            Op::Switch | Op::SwitchX => {
                let np = v.jump_to(a, v.switch_value(op == Op::SwitchX, b, pos, end, ctx));
                if np == JT_RET {
                    ret!();
                } else {
                    pc = np;
                }
            }
            Op::Path => {
                let Some(path) = v.plain_path(pos, end, b == 1) else {
                    pc = t;
                    continue;
                };
                let head = a as u32 | if path.global { F_GLOBAL << 16 } else { 0 };
                let node = new_rec!(head, par, pos, path.end, NONE);
                let mut s = path.first;
                for _ in 0..path.nseg {
                    // SAFETY: `plain_path` verified every segment token `s < end <= n_tokens <= aux.len()`.
                    let seg_aux = unsafe { *aux.get_unchecked(s as usize) };
                    new_rec!(PATH_SEG as u32, node, s, s + 1, seg_aux);
                    s += 3;
                }
                lastrec = node;
                lasttok = pos;
                pos = path.end;
                pc += 1;
            }
            Op::BinOp => {
                let o = v.binop_decode(pos, end);
                if o.kind == 0 || o.lp < (ctx & CTX_MINP_MASK as u32) || pos == blkpos {
                    pc = t;
                    continue;
                }
                wrap_rec!(o.kind | o.flags << 16, 5);
                pos += o.len;
                if o.kind == K_E_CAST {
                    pc = a as u32;
                } else if o.kind == K_E_RANGE {
                    pc = b as u32;
                } else {
                    // SAFETY: `wrap_rec!(.., 5)` verified `sp + 5 <= cap`, and `push_frame!` advanced `sp` by 4.
                    unsafe { *stk.get_unchecked_mut(sp as usize) = (pc + 1) | ctx << 12 };
                    sp += 1;
                    ctx = (ctx & !(CTX_MINP_MASK as u32 | CTX_STMT as u32)) | o.rp;
                    pc = c3 as u32;
                }
            }
            Op::Attr => {
                let (inner, m) = match v.attr_at(pos, end) {
                    Ok(at) => at,
                    Err(code) => fail!(code),
                };
                let pay = if pos + 2 + (inner as u32) < m { aux[pos as usize + 2 + inner as usize] } else { NONE };
                let rec = new_rec!(a as u32 | (inner as u32) << 16, par, pos, m + 1, pay);
                lastrec = rec;
                lasttok = pos;
                pos = m + 1;
                pc += 1;
            }
        }
    }
    w.cur.next = cbase;
    w.cur.left = cleft;
    UnitResult {
        err_pos: if fail != 0 { fail_pos } else { NONE },
        err_code: fail,
        steps: fuel0.wrapping_sub(fuel),
        max_sp: maxsp,
    }
}
