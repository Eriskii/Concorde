//! The transcriber interpreter: runs the `T_*` program of an arm against the bindings and produces a *plan*, a list
//! of token copies. Writing the plan (`write_plan`, or `shaders/write.metal` with one thread per op) is the only part
//! that touches output tokens, so big expansions are parallel per output token while the sequential part (loops,
//! lookups) only produces a few ops per substituted metavariable.
//!
//! Plan op, 8 words: `[w0, a, b, c, ctx, out_off, exp, pad]`. `P_COPY_*`: tokens `a..a+b`; `P_EMIT`: one token with
//! kind `w0 >> 8 & 255`, flags `w0 >> 16 & 255`, span `a..b`, aux `c`. `ctx` is the output syntax context (copies from
//! the invocation keep their own). `out_off` is the offset in the expansion's output, `exp` its index in the round.
//! Bit 24 of `w0` (`PF_CONT`) says the next op continues the same source run, so the last token keeps its `JOINT`
//! flag; every other op ends with the flag cleared (a glued pair is one token in rustc and must not re-glue with
//! whatever follows).

use crate::bindings::{LookupErr, Tables};
use crate::frag::{Rec, ty};
use crate::isa::*;
use crate::program::Program;
use crate::tok::*;
use eris_lex::sym::*;

pub type PlanOp = [u32; 8];
pub const CH: u32 = 64;
pub const PF_CONT: u32 = 1 << 24;
pub const MAX_FUEL: u32 = 1 << 24;
/// Flag of `T_VAR` (bits of `w0 >> 8`): the variable is followed by `::`.
pub const VF_PATH_PREFIX: u32 = 1;

#[derive(Default, Clone)]
pub struct PlanOut {
    pub status: u32,
    pub n_tok: u32,
    pub ops: Vec<PlanOp>,
}

struct P<'a> {
    out: PlanOut,
    t: &'a Toks,
    cap: usize,
}

impl P<'_> {
    fn push(&mut self, w0: u32, a: u32, b: u32, c: u32, ctx: u32, len: u32) -> bool {
        if self.out.ops.len() >= self.cap {
            self.out.status = PS_OVER_OPS;
            return false;
        }
        self.out.ops.push([w0, a, b, c, ctx, self.out.n_tok, 0, 0]);
        self.out.n_tok += len;
        true
    }
    fn copy(&mut self, opc: u32, mut lo: u32, mut len: u32, ctx: u32) -> bool {
        while len > 0 {
            let n = len.min(CH);
            let cont = if n < len { PF_CONT } else { 0 };
            if !self.push(opc | cont, lo, n, 0, ctx, n) {
                return false;
            }
            lo += n;
            len -= n;
        }
        true
    }
    fn emit(&mut self, k: u8, flags: u8, lo: u32, hi: u32, aux: u32, ctx: u32) -> bool {
        self.push(P_EMIT | (k as u32) << 8 | (flags as u32) << 16, lo, hi, aux, ctx, 1)
    }
    fn emit_punct(&mut self, c: u8, at: u32) -> bool {
        self.emit(kind::PUNCT, F_INVIS, self.t.lo[at as usize], self.t.lo[at as usize], c as u32, 0)
    }
}

fn lookup_err(e: LookupErr) -> u32 {
    match e {
        LookupErr::NotRepeating | LookupErr::Index => PS_BAD_REPEAT,
    }
}

/// How a substituted fragment is wrapped.
enum Wrap {
    None,
    Paren,
    Angle,
}

fn wrap_for(fk: u32, flags: u32, t: &Toks, lo: usize, hi: usize) -> Wrap {
    let n = hi - lo;
    let v = t.view();
    match fk {
        FK_EXPR | FK_EXPR_2021 => {
            let atomic = n <= 1
                || (kind::is_open(t.kind[lo]) && t.kind[lo] != kind::OPEN_BRACE && group_end(&v, lo, hi) == hi - 1)
                || (lo..hi).all(|i| t.kind[i] == kind::IDENT || (t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32));
            if atomic { Wrap::None } else { Wrap::Paren }
        }
        FK_TY => {
            let rec = Rec { v, end: hi };
            let plain = n > 0
                && t.kind[lo] == kind::IDENT
                && !matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FN | KW_FOR | KW_UNSAFE | KW_EXTERN)
                && ty::skip_path(&rec, lo) == hi as u32;
            let generic = (lo..hi).any(|i| t.kind[i] == kind::PUNCT && t.aux[i] == b'<' as u32);
            let group = n > 0 && kind::is_open(t.kind[lo]) && group_end(&v, lo, hi) == hi - 1;
            if plain && !generic || group {
                Wrap::None
            } else if flags & VF_PATH_PREFIX != 0 {
                Wrap::Angle
            } else if plain {
                Wrap::None
            } else if n > 0 && matches!(t.aux[lo], KW_DYN | KW_IMPL | KW_FOR) && t.kind[lo] == kind::IDENT {
                Wrap::Paren
            } else {
                Wrap::None
            }
        }
        FK_LITERAL if n == 2 && t.kind[lo] == kind::PUNCT => Wrap::Paren,
        _ => Wrap::None,
    }
}

/// Runs the transcriber of `arm`. `ctx_base + class` is the output context of def tokens of context class `class`.
pub fn plan_arm(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    src: &Source,
    ctx_base: u32,
    op_cap: usize,
) -> PlanOut {
    plan_arm_host(prog, arm, tab, t, src, ctx_base, op_cap, None)
}

/// Interns the text of a new identifier (`${concat(..)}`): only the CPU interpreter can do that.
pub type Intern<'a> = &'a mut dyn FnMut(&[u8]) -> u32;

#[allow(clippy::too_many_arguments)]
pub fn plan_arm_host(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    src: &Source,
    ctx_base: u32,
    op_cap: usize,
    mut host: Option<Intern>,
) -> PlanOut {
    let mut p = P { out: PlanOut::default(), t, cap: op_cap };
    let st = run(prog, arm, tab, t, src, ctx_base, &mut p, &mut host);
    p.out.status = if p.out.status != PS_OK { p.out.status } else { st };
    p.out
}

#[allow(clippy::too_many_arguments)]
fn run(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    src: &Source,
    ctx_base: u32,
    p: &mut P,
    host: &mut Option<Intern>,
) -> u32 {
    let mut pc = prog.arms[arm as usize][1] as usize;
    let mut depth = 0usize;
    let (mut idx, mut cnt, mut rpc) = ([0u32; MAX_DEPTH], [0u32; MAX_DEPTH], [0usize; MAX_DEPTH]);
    let mut fuel = 0u32;
    macro_rules! ok {
        ($e:expr) => {
            if !$e {
                return PS_OVER_OPS;
            }
        };
    }
    loop {
        fuel += 1;
        if fuel > MAX_FUEL {
            return PS_FUEL;
        }
        let i = prog.code[pc];
        match op(&i) {
            T_COPY => ok!(p.copy(P_COPY_DEF, i[1], i[2], ctx_base + i[3])),
            T_VAR => {
                let [lo, hi] = match tab.lookup(prog, i[1], &idx[..depth]) {
                    Ok(r) => r,
                    Err(e) => return lookup_err(e),
                };
                let fk = prog.bind_info(arm, i[1]).frag;
                let w = wrap_for(fk, flags(&i), t, lo as usize, hi as usize);
                let at = lo.min(t.len() as u32 - 1);
                match w {
                    Wrap::None => {}
                    Wrap::Paren => {
                        ok!(p.emit(kind::OPEN_PAREN, F_INVIS, t.lo[at as usize], t.lo[at as usize], b'(' as u32, 0))
                    }
                    Wrap::Angle => ok!(p.emit_punct(b'<', at)),
                }
                ok!(p.copy(P_COPY_ARG, lo, hi - lo, 0));
                match w {
                    Wrap::None => {}
                    Wrap::Paren => {
                        ok!(p.emit(kind::CLOSE_PAREN, F_INVIS, t.lo[at as usize], t.lo[at as usize], b')' as u32, 0))
                    }
                    Wrap::Angle => ok!(p.emit_punct(b'>', at)),
                }
            }
            T_REP => {
                if depth >= MAX_DEPTH {
                    return PS_DEPTH;
                }
                let nv = i[3] as usize;
                let mut n: Option<u32> = None;
                for k in 0..nv {
                    let x = prog.code[pc + 1 + k][1];
                    match tab.iter_count(prog, x, &idx[..depth]) {
                        Err(e) => return lookup_err(e),
                        Ok(None) => {}
                        Ok(Some(c)) => match n {
                            None => n = Some(c),
                            Some(m) if m != c => return PS_BAD_REPEAT,
                            _ => {}
                        },
                    }
                }
                let Some(n) = n else { return PS_BAD_REPEAT };
                if n == 0 {
                    pc += i[1] as usize;
                } else {
                    idx[depth] = 0;
                    cnt[depth] = n;
                    rpc[depth] = pc;
                    depth += 1;
                    pc += nv;
                }
            }
            T_RV => {}
            T_REPEND => {
                let d = depth - 1;
                idx[d] += 1;
                if idx[d] < cnt[d] {
                    let r = prog.code[rpc[d]];
                    if r[2] != NONE {
                        ok!(p.copy(P_COPY_DEF, r[2], flags(&r) >> 16, ctx_base + (flags(&r) & 0xFFFF)));
                    }
                    pc -= i[1] as usize;
                    continue;
                }
                depth = d;
            }
            T_CRATE => {
                ok!(p.emit(kind::IDENT, 0, t.lo[i[2] as usize], t.hi[i[2] as usize], DOLLAR_CRATE, ctx_base + i[1]))
            }
            T_IDX | T_LEN | T_COUNT => {
                let v = match op(&i) {
                    T_IDX | T_LEN => {
                        if i[1] as usize >= depth {
                            return PS_BAD_REPEAT;
                        }
                        let d = depth - 1 - i[1] as usize;
                        if op(&i) == T_IDX { idx[d] } else { cnt[d] }
                    }
                    _ => match tab.count(prog, i[1], i[2], &idx[..depth]) {
                        Ok(v) => v,
                        Err(e) => return lookup_err(e),
                    },
                };
                if v >= NUM_TEXTS {
                    return PS_NEEDS_HOST;
                }
                let (lo, hi) = src.num_text(v);
                ok!(p.emit(kind::LIT_INT, 0, lo, hi, NO_SYM, 0));
            }
            T_CONCAT => {
                let Some(intern) = host.as_mut() else { return PS_NEEDS_HOST };
                // Pieces: identifiers, literals and `$x`, separated by commas.
                let mut name = String::new();
                let mut k = i[1] as usize;
                let end = k + i[2] as usize;
                while k < end {
                    if t.kind[k] == kind::PUNCT && t.aux[k] == b'$' as u32 && k + 1 < end {
                        let x = (0..prog.arm_bindings(arm)).find(|&x| prog.bind_name(arm, x) == t.aux[k + 1]);
                        let Some(x) = x else { return PS_BAD_REPEAT };
                        let [lo, hi] = match tab.lookup(prog, x, &idx[..depth]) {
                            Ok(r) => r,
                            Err(e) => return lookup_err(e),
                        };
                        for q in lo..hi {
                            name.push_str(&piece_text(t, src, q as usize));
                        }
                        k += 2;
                    } else if t.kind[k] == kind::PUNCT && t.aux[k] == b',' as u32 {
                        k += 1;
                    } else {
                        name.push_str(&piece_text(t, src, k));
                        k += 1;
                    }
                }
                let sym = intern(name.as_bytes());
                let first = i[1] as usize;
                ok!(p.emit(kind::IDENT, 0, t.lo[first], t.hi[first], sym, ctx_base + i[3]));
            }
            T_END => return PS_OK,
            _ => return PS_BAD_REPEAT,
        }
        pc += 1;
    }
}

fn piece_text(t: &Toks, src: &Source, i: usize) -> String {
    let text = String::from_utf8_lossy(src.text(t.lo[i], t.hi[i])).to_string();
    match t.kind[i] {
        kind::LIT_STR => text.trim_matches('"').to_string(),
        _ => text.trim_start_matches("r#").to_string(),
    }
}

/// Appends the plan's tokens to `t` (the invocation's tokens and the definition are read from the same buffer).
pub fn write_plan(plan: &PlanOut, t: &mut Toks) {
    let ops = &plan.ops;
    for (n, o) in ops.iter().enumerate() {
        let op_ = o[0] & 0xFF;
        let first = t.len();
        match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                for k in 0..o[2] {
                    let s = (o[1] + k) as usize;
                    let c = if op_ == P_COPY_DEF { o[4] } else { t.ctx[s] };
                    t.push(t.kind[s], t.flags[s], t.lo[s], t.hi[s], t.aux[s], c);
                }
            }
            _ => {
                t.push((o[0] >> 8 & 255) as u8, (o[0] >> 16 & 255) as u8, o[1], o[2], o[3], o[4]);
            }
        }
        let cont = o[0] & PF_CONT != 0 && n + 1 < ops.len();
        if !cont && t.len() > first {
            let last = t.len() - 1;
            t.flags[last] &= !F_JOINT;
        }
    }
}
