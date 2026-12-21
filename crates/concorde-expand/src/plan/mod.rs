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
//! whatever follows). Bit 25 (`PF_ALONE`, on the last op of a substituted fragment) sets `F_ALONE` on its last token.

mod wrap;
mod write;
use crate::bindings::{LookupErr, Tables};
use crate::isa::*;
use crate::program::Program;
use crate::tok::*;
use wrap::*;
pub use write::{Cols, SrcCols, write_plan, write_plan_raw, write_plan_raw_in, write_plan_raw_kfa, write_plan_raw_rebased};

pub type PlanOp = [u32; 8];
pub const CH: u32 = 64;
pub const PF_CONT: u32 = 1 << 24;
pub const PF_ALONE: u32 = 1 << 25;
pub const MAX_FUEL: u32 = 1 << 24;
/// Flag of `T_VAR` (bits of `w0 >> 8`): the variable is followed by `::`.
pub const VF_PATH_PREFIX: u32 = 1;
/// Flag of `T_VAR`: an empty `vis` fragment here is written as an empty invisible group (`compile::transcriber`).
pub const VF_EMPTY_GROUP: u32 = 2;
/// Flag of `T_VAR`: the variable is followed by `<` (`1 as $t << n`): a `ty` fragment there keeps rustc's invisible
/// group, so the `<` cannot open generic arguments of its last segment.
pub const VF_LT_AFTER: u32 = 4;

/// A function body that the transcriber left out (`T_BODY` with deferral on): the output holds the two braces, and
/// this says how to produce what goes between them. See `driver::defer`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeferRec {
    /// Offset of the placeholder `{` in the expansion's output tokens.
    pub out_off: u32,
    /// First instruction of the region (the `T_COPY` of the opening brace) and the number of instructions in it.
    pub pc: u32,
    pub n: u32,
    /// Repetition depth at that point; `depth` (index, count) pairs are at `PlanOut::stack[stack..]`.
    pub depth: u32,
    pub stack: u32,
}

#[derive(Default, Clone)]
pub struct PlanOut {
    pub status: u32,
    pub n_tok: u32,
    pub ops: Vec<PlanOp>,
    pub defers: Vec<DeferRec>,
    pub stack: Vec<u32>,
}

impl PlanOut {
    pub fn clear(&mut self) {
        self.status = PS_OK;
        self.n_tok = 0;
        self.ops.clear();
        self.defers.clear();
        self.stack.clear();
    }

    /// Shifts every output context synthesized by this plan from `old_base + class` to `new_base + class` so a
    /// pre-planned `macro_rules!` expansion stays valid when an earlier call in the same round changes `hyg.ctx.len()`.
    pub fn rebase(&mut self, old_base: u32, new_base: u32) {
        if old_base == new_base {
            return;
        }
        let delta = new_base.wrapping_sub(old_base);
        for o in &mut self.ops {
            if o[0] & 0xFF != P_COPY_ARG && o[4] >= old_base {
                o[4] = o[4].wrapping_add(delta);
            }
        }
    }

    /// Rewrites copied definition tokens (`P_COPY_DEF`) to `call_ctx` for `MF_TRANSPARENT` macros while keeping
    /// `P_EMIT` (`$crate`) contexts at `ctx_base + class`.
    pub fn make_transparent(&mut self, call_ctx: u32) {
        for o in &mut self.ops {
            if o[0] & 0xFF == P_COPY_DEF {
                o[4] = call_ctx;
            }
        }
    }
}

struct P<'a> {
    out: &'a mut PlanOut,
    t: &'a Toks,
    cap: usize,
    defer: bool,
}

/// Where the transcriber starts and stops: the whole arm, or one deferred region with the repetition indices it was
/// reached with.
#[derive(Clone, Copy)]
pub struct Entry {
    pub pc: usize,
    pub end: usize,
    pub depth: usize,
    pub idx: [u32; MAX_DEPTH],
    pub cnt: [u32; MAX_DEPTH],
}

impl Entry {
    pub fn arm(prog: &Program, arm: u32) -> Entry {
        Entry {
            pc: prog.arms[arm as usize][1] as usize,
            end: usize::MAX,
            depth: 0,
            idx: [0; MAX_DEPTH],
            cnt: [0; MAX_DEPTH],
        }
    }
    /// The region recorded by `rec`; `stack` is the `PlanOut::stack` words it points into (from `rec.stack`).
    pub fn region(rec: &DeferRec, stack: &[u32]) -> Entry {
        let mut e = Entry {
            pc: rec.pc as usize,
            end: (rec.pc + rec.n) as usize,
            depth: rec.depth as usize,
            idx: [0; MAX_DEPTH],
            cnt: [0; MAX_DEPTH],
        };
        for d in 0..e.depth {
            e.idx[d] = stack[2 * d];
            e.cnt[d] = stack[2 * d + 1];
        }
        e
    }
}

impl P<'_> {
    #[inline]
    fn push(&mut self, w0: u32, a: u32, b: u32, c: u32, ctx: u32, len: u32) -> bool {
        if self.out.ops.len() >= self.cap {
            self.out.status = PS_OVER_OPS;
            return false;
        }
        self.out.ops.push([w0, a, b, c, ctx, self.out.n_tok, 0, 0]);
        self.out.n_tok += len;
        true
    }
    #[inline]
    fn copy(&mut self, opc: u32, lo: u32, len: u32, ctx: u32) -> bool {
        self.copy_with(opc, lo, len, ctx, 0)
    }
    /// `copy`, with `last` (`PF_ALONE` or 0) on the op that ends the run.
    #[inline]
    fn copy_with(&mut self, opc: u32, mut lo: u32, mut len: u32, ctx: u32, last: u32) -> bool {
        if len == 0 {
            return true;
        }
        // On CPU builds with default cap (`OP_CAP`), emit one contiguous `PlanOp` per template/argument run instead
        // of chopping into `CH = 64` chunks (fewer `PlanOp` pushes and single bulk `copy_from_slice` per run).
        // Explicit smaller test caps (e.g. `gpu_vs_cpu` `PS_OVER_OPS` parity tests) keep `CH = 64` chunking.
        if self.cap >= crate::expand::OP_CAP {
            return self.push(opc | last, lo, len, 0, ctx, len);
        }
        while len > 0 {
            let n = len.min(CH);
            let cont = if n < len { PF_CONT } else { last };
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
    /// Emits a punctuation token with explicit flags; `cont` keeps its `F_JOINT` spacing (the next op continues the
    /// token run), as `P_COPY_*` does with `PF_CONT`.
    fn emit_punct_joined(&mut self, c: u8, at: u32, flags: u8, cont: bool) -> bool {
        let w0 = P_EMIT
            | (kind::PUNCT as u32) << 8
            | (flags as u32) << 16
            | if cont { PF_CONT } else { 0 };
        self.push(w0, self.t.lo[at as usize], self.t.lo[at as usize], c as u32, 0, 1)
    }
    /// Copies a `$p:path` fragment, turning outer segment generic arguments `<..>` into turbofish `::<..>`: rustc
    /// substitutes a `path` fragment as an `NtPath` (so `Punctuated<Meta, Token![,]>::parse_terminated` stays a
    /// path in expression position), while our tokens have no such nonterminal and the parser requires `::<` there.
    fn copy_path_arg(&mut self, lo: u32, hi: u32, last: u32) -> bool {
        let (lo, hi) = (lo as usize, hi as usize);
        let mut start = lo;
        let mut i = lo;
        let mut group = 0u32;
        let mut angle = 0u32;
        while i < hi {
            let k = self.t.kind[i];
            if kind::is_open(k) {
                group += 1;
                i += 1;
                continue;
            }
            if kind::is_close(k) {
                group = group.saturating_sub(1);
                i += 1;
                continue;
            }
            if group == 0 && k == kind::PUNCT {
                let ch = self.t.aux[i];
                if ch == b'<' as u32 {
                    if angle == 0 && i > lo && self.t.kind[i - 1] == kind::IDENT {
                        if !self.copy_with(P_COPY_ARG, start as u32, (i - start) as u32, 0, 0) {
                            return false;
                        }
                        if !self.emit_punct_joined(b':', i as u32, F_JOINT, true) {
                            return false;
                        }
                        if !self.emit_punct_joined(b':', i as u32, 0, false) {
                            return false;
                        }
                        start = i;
                    }
                    angle += 1;
                    i += 1;
                    continue;
                }
                if ch == b'>' as u32 && angle > 0 {
                    let arrow = i > lo
                        && self.t.kind[i - 1] == kind::PUNCT
                        && matches!(self.t.aux[i - 1], x if x == b'-' as u32 || x == b'=' as u32)
                        && self.t.flags[i - 1] & F_JOINT != 0;
                    if !arrow {
                        angle -= 1;
                    }
                    i += 1;
                    continue;
                }
            }
            i += 1;
        }
        self.copy_with(P_COPY_ARG, start as u32, (hi - start) as u32, 0, last)
    }
}

fn lookup_err(e: LookupErr) -> u32 {
    match e {
        LookupErr::NotRepeating | LookupErr::Index => PS_BAD_REPEAT,
    }
}

/// Interns the text of a new identifier (`${concat(..)}`): only the CPU interpreter can do that.
pub type Intern<'a> = &'a mut dyn FnMut(&[u8]) -> u32;

/// Runs the transcriber of `arm` (`ctx_base + class` is the output context of def tokens of context class `class`):
/// `defer` leaves `T_BODY` regions out (recording them in the result), `entry` selects the
/// stretch of the transcriber to run.
#[allow(clippy::too_many_arguments)]
pub fn plan_entry(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    src: &Source,
    ctx_base: u32,
    op_cap: usize,
    host: Option<Intern>,
    defer: bool,
    entry: &Entry,
) -> PlanOut {
    plan_entry_in(prog, arm, tab, t, t, src, ctx_base, op_cap, host, defer, entry)
}

/// `plan_entry` with the arguments in `t` and the macro's definition in `def`: `P_COPY_ARG` ops then copy from `t`,
/// `P_COPY_DEF` ops from `def` (`write_plan_raw_in`).
#[allow(clippy::too_many_arguments)]
pub fn plan_entry_in(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    def: &Toks,
    src: &Source,
    ctx_base: u32,
    op_cap: usize,
    host: Option<Intern>,
    defer: bool,
    entry: &Entry,
) -> PlanOut {
    let mut out = PlanOut::default();
    plan_entry_into(prog, arm, tab, t, def, src, ctx_base, op_cap, host, defer, entry, &mut out);
    out
}

/// `plan_entry_in` reusing an existing `PlanOut` buffer across invocations on a worker thread.
#[allow(clippy::too_many_arguments)]
pub fn plan_entry_into(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    def: &Toks,
    src: &Source,
    ctx_base: u32,
    op_cap: usize,
    mut host: Option<Intern>,
    defer: bool,
    entry: &Entry,
    out: &mut PlanOut,
) {
    out.clear();
    let mut p = P { out, t, cap: op_cap, defer };
    let st = run(prog, arm, tab, t, def, src, ctx_base, &mut p, &mut host, entry);
    p.out.status = if p.out.status != PS_OK { p.out.status } else { st };
}

#[allow(clippy::too_many_arguments)]
fn run(
    prog: &Program,
    arm: u32,
    tab: &Tables,
    t: &Toks,
    def: &Toks,
    src: &Source,
    ctx_base: u32,
    p: &mut P,
    host: &mut Option<Intern>,
    entry: &Entry,
) -> u32 {
    let mut pc = entry.pc;
    let mut depth = entry.depth;
    let (mut idx, mut cnt, mut rpc) = (entry.idx, entry.cnt, [0usize; MAX_DEPTH]);
    let mut fuel = 0u32;
    macro_rules! ok {
        ($e:expr) => {
            if !$e {
                return PS_OVER_OPS;
            }
        };
    }
    loop {
        if pc == entry.end {
            return PS_OK;
        }
        fuel += 1;
        if fuel > MAX_FUEL {
            return PS_FUEL;
        }
        let i = prog.code[pc];
        match op(&i) {
            T_COPY => ok!(p.copy(P_COPY_DEF, i[1], i[2], ctx_base + i[3])),
            T_VAR => {
                let [lo, mut hi] = match tab.lookup(prog, i[1], &idx[..depth]) {
                    Ok(r) => r,
                    Err(e) => return lookup_err(e),
                };
                let fk = tab.binfo[i[1] as usize].frag;
                // Fast path for fragments that are never wrapped (`ident`, `tt`, `lifetime`, `block`): skips
                // `empty_group`, `wrap_for`, and wrapper emission checks.
                if matches!(fk, FK_IDENT | FK_TT | FK_LIFETIME | FK_BLOCK) {
                    let alone = if fk != FK_TT { PF_ALONE } else { 0 };
                    ok!(p.copy_with(P_COPY_ARG, lo, hi - lo, 0, alone));
                } else {
                    // An empty `vis` another macro passed on (`VF_EMPTY_GROUP`, the invisible group `skip_vis` matched)
                    // is empty again: nothing (pin-project-lite's `$proj_vis fn project` of a private struct), or a new
                    // group before a closing delimiter.
                    if fk == FK_VIS && hi == lo + 2 && wrap::empty_group(t, lo as usize) {
                        hi = lo;
                    }
                    let w = wrap_for(fk, flags(&i), t, lo as usize, hi as usize);
                    let at = lo.min(t.len() as u32 - 1);
                    match w {
                        Wrap::None => {}
                        Wrap::Paren => {
                            ok!(p.emit(
                                kind::OPEN_PAREN,
                                F_INVIS,
                                t.lo[at as usize],
                                t.lo[at as usize],
                                b'(' as u32,
                                0
                            ))
                        }
                        Wrap::Angle => ok!(p.emit_punct(b'<', at)),
                    }
                    // rustc's substitution is `Alone` (an `NtIdent`, or the invisible group around a fragment): the
                    // fragment's last token says so, unless invisible parentheses (whose close is `Alone`) wrap it.
                    let alone = if !matches!(w, Wrap::Paren) { PF_ALONE } else { 0 };
                    ok!(if fk == FK_PATH {
                        p.copy_path_arg(lo, hi, alone)
                    } else {
                        p.copy_with(P_COPY_ARG, lo, hi - lo, 0, alone)
                    });
                    match w {
                        Wrap::None => {}
                        Wrap::Paren => {
                            ok!(p.emit(
                                kind::CLOSE_PAREN,
                                F_INVIS,
                                t.lo[at as usize],
                                t.lo[at as usize],
                                b')' as u32,
                                0
                            ))
                        }
                        Wrap::Angle => ok!(p.emit_punct(b'>', at)),
                    }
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
                ok!(p.emit(kind::IDENT, 0, def.lo[i[2] as usize], def.hi[i[2] as usize], DOLLAR_CRATE, ctx_base + i[1]))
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
                    if def.kind[k] == kind::PUNCT && def.aux[k] == b'$' as u32 && k + 1 < end {
                        let x = (0..prog.arm_bindings(arm)).find(|&x| prog.bind_name(arm, x) == def.aux[k + 1]);
                        let Some(x) = x else { return PS_BAD_REPEAT };
                        let [lo, hi] = match tab.lookup(prog, x, &idx[..depth]) {
                            Ok(r) => r,
                            Err(e) => return lookup_err(e),
                        };
                        for q in lo..hi {
                            name.push_str(&piece_text(t, src, q as usize));
                        }
                        k += 2;
                    } else if def.kind[k] == kind::PUNCT && def.aux[k] == b',' as u32 {
                        k += 1;
                    } else {
                        name.push_str(&piece_text(def, src, k));
                        k += 1;
                    }
                }
                let sym = intern(name.as_bytes());
                let first = i[1] as usize;
                ok!(p.emit(kind::IDENT, 0, def.lo[first], def.hi[first], sym, ctx_base + i[3]));
            }
            T_BODY if p.defer => {
                let rec = DeferRec {
                    out_off: p.out.n_tok,
                    pc: pc as u32 + 1,
                    n: i[1],
                    depth: depth as u32,
                    stack: p.out.stack.len() as u32,
                };
                for d in 0..depth {
                    p.out.stack.push(idx[d]);
                    p.out.stack.push(cnt[d]);
                }
                p.out.defers.push(rec);
                let (co, cc) = (flags(&i) & 0xFFF, flags(&i) >> 12);
                ok!(p.copy(P_COPY_DEF, i[2], 1, ctx_base + co));
                ok!(p.copy(P_COPY_DEF, i[3], 1, ctx_base + cc));
                pc += i[1] as usize;
            }
            T_BODY => {}
            T_END => return PS_OK,
            _ => return PS_BAD_REPEAT,
        }
        pc += 1;
    }
}
