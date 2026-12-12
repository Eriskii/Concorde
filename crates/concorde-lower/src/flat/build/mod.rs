//! The resolve walk: one instance's typed body to a flat program (`prog.rs`), on the CPU, for the constructs the flat
//! path covers. It walks the body exactly as the lowerer does (`item.rs`, `expr.rs`, `expr_ctl.rs`, `stmt.rs`,
//! `call.rs`) and makes the same queries of the world in the same order (types, layouts, drop needs, instances,
//! function ids), so its effects on the shard's state are the lowerer's. Where the lowerer would emit ops it appends
//! instructions; where it would take a path the flat path does not cover, the walk stops (`Bail`) before anything the
//! lowerer would not have done, and the lowerer lowers the instance from the start: what the walk did is then a prefix
//! of what the lowerer does.

mod expr;

use super::prog::{NO_SC, Prog, op};
use super::twin;
use crate::cx::Cx;
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_check::cx::Adj;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::ModuleBuf;
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::tcx::FxMap;

/// Why the walk stopped: the lowerer takes the instance (its own error, if any, becomes the stub's reason). The site
/// (file and line of the walk) is kept for the counts of `CONCORDE_FLAT_TIME`.
#[derive(Debug, Clone, Copy)]
pub struct Bail(pub &'static str, pub u32);

macro_rules! bail {
    () => {
        $crate::flat::build::Bail(file!(), line!())
    };
}
pub(crate) use bail;

pub type B<T> = Result<T, Bail>;

/// A value or place of the walk: the instruction that made it (its value table entry) and its type.
#[derive(Clone, Copy, Debug)]
pub struct Sv {
    pub i: u32,
    pub t: u32,
    pub place: bool,
}

/// What a layout gives the walk: size, alignment, scalar class.
#[derive(Clone, Copy)]
pub struct Tl {
    pub size: u32,
    pub align: u32,
    pub sc: u32,
}

/// Bytes of narrow slots a function may allocate before some could fall out of direct reach (4 KiB, less the
/// outgoing-argument area); the walk counts an upper bound per instruction and stops beyond it.
const SLOT_BUDGET: u32 = 4096 - 192 - 64;

/// Per-shard scratch the walk reuses from one function to the next.
#[derive(Default)]
pub struct Scratch {
    pub locals: FxMap<u32, (u32, u32)>,
    pub tmemo: FxMap<u32, u32>,
}

pub struct Fb<'w, 'c, 'a> {
    pub cx: &'c mut Cx<'a>,
    pub m: &'c mut ModuleBuf,
    pub tb: &'w TypedBody,
    pub args: &'w [u32],
    pub p: &'c mut Prog,
    pub sc: &'c mut Scratch,
    pub ret_ty: u32,
    /// Upper bound of the narrow slot bytes allocated so far.
    pub slots: u32,
}

/// The node kinds the walk may meet: a body with any other stops it before its first query (most bodies the walk
/// does not cover are told apart here, at the cost of one pass over their kinds).
const KINDS: [u64; 3] = {
    let mut m = [0u64; 3];
    let ks = [
        k::FN,
        k::PARAMS,
        k::PARAM,
        k::SELF_PARAM,
        k::PAT_IDENT,
        k::ATTR,
        k::NAME,
        k::PATH_SEG,
        k::GENERIC_ARGS,
        k::ASSOC_BINDING,
        k::LIFETIME,
        k::LIFETIME_BOUND,
        k::TRAIT_BOUND,
        k::USE_BOUND,
        k::BINDER,
        k::CONST_ARG,
        k::ARRAY_LEN,
        k::STMT_LET,
        k::STMT_EXPR,
        k::STMT_SEMI,
        k::E_LIT,
        k::E_PATH,
        k::E_CALL,
        k::E_METHOD,
        k::E_BLOCK,
        k::E_PAREN,
    ];
    let mut i = 0;
    while i < ks.len() {
        m[ks[i] as usize / 64] |= 1 << (ks[i] % 64);
        i += 1;
    }
    // Types (casts, `let` annotations, turbofish arguments): the walk reads node types, never these nodes.
    let mut t = k::TY_PATH;
    while t <= k::TY_TYPEOF {
        m[t as usize / 64] |= 1 << (t % 64);
        t += 1;
    }
    m
};

fn covers_kinds(kinds: &[u16]) -> bool {
    kinds.iter().all(|&x| (x as usize) < 192 && KINDS[x as usize / 64] & (1 << (x % 64)) != 0)
}

/// Whether `CONCORDE_CALL_TRACE` is on (the lowerer then writes a trace call into every function).
fn call_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_CALL_TRACE").is_some_and(|v| v == "1"))
}

impl<'w, 'c, 'a> Fb<'w, 'c, 'a> {
    fn nk(&self, n: u32) -> u16 {
        self.tb.body.kind[n as usize]
    }

    fn fl(&self, n: u32) -> u32 {
        self.tb.body.flags[n as usize]
    }

    /// The `i`-th child of `n` that is not an attribute.
    fn kid(&self, n: u32, i: usize) -> B<u32> {
        let b = &self.tb.body;
        b.children(n).filter(|&c| b.kind[c as usize] != k::ATTR).nth(i).ok_or(bail!())
    }

    fn budget(&mut self, bytes: u32) -> B<()> {
        self.slots += bytes;
        if self.slots > SLOT_BUDGET { Err(bail!()) } else { Ok(()) }
    }

    fn ins(&mut self, opc: u32, w: &[u32], bytes: u32) -> B<u32> {
        self.budget(bytes)?;
        if self.p.n_instr() + 1 >= twin::MAX_INSTR || self.p.cur_words() + w.len() as u32 + 1 > twin::MAX_FN_WORDS {
            return Err(bail!());
        }
        Ok(self.p.ins(opc, w))
    }

    fn mono(&mut self, t: u32) -> B<u32> {
        if let Some(&r) = self.sc.tmemo.get(&t) {
            return Ok(r);
        }
        let r = self.cx.mono(t, self.args).map_err(|_| bail!())?;
        self.sc.tmemo.insert(t, r);
        Ok(r)
    }

    fn nty(&mut self, n: u32) -> B<u32> {
        let t = self.tb.ty[n as usize];
        if t == 0 {
            return Err(bail!());
        }
        self.mono(t)
    }

    fn tl(&mut self, t: u32) -> B<Tl> {
        let l = self.cx.tl(t).map_err(|_| bail!())?;
        Ok(Tl { size: l.size, align: l.align, sc: l.sc.map_or(NO_SC, |s| s as u32) })
    }

    fn abi(size: u32) -> u32 {
        match size {
            0 => 0,
            1..=8 => 1,
            9..=16 => 2,
            _ => 3,
        }
    }

    /// `Fx::lower_item` for an instance of kind `ITEM`.
    pub fn item(cx: &'c mut Cx<'a>, m: &'c mut ModuleBuf, key: &Key, p: &'c mut Prog, sc: &'c mut Scratch) -> B<()> {
        if key.kind != kind::ITEM || cx.small_reserve > 0 || call_trace() {
            return Err(bail!());
        }
        let tb = cx.body_of(key.def).map_err(|_| bail!())?;
        if !covers_kinds(&tb.body.kind) {
            return Err(bail!());
        }
        sc.locals.clear();
        sc.tmemo.clear();
        let mut fb = Fb { cx, m, tb: &tb, args: &key.args, p, sc, ret_ty: 0, slots: 0 };
        fb.lower_item(key.def)
    }

    fn lower_item(&mut self, def: u32) -> B<()> {
        let tb = self.tb;
        if matches!(self.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC) {
            // `promote` only changes `&rvalue`, which the walk does not cover.
        }
        let ret = self.mono(tb.ret)?;
        self.ret_ty = ret;
        let mut pts = Vec::with_capacity(tb.params.len());
        for &pt in &tb.params {
            pts.push(self.mono(pt)?);
        }
        if self.cx.track_caller(def) {
            return Err(bail!());
        }
        let pls = self.incoming(&pts, ret)?;
        self.ins(op::BEGIN, &[], 0)?;
        let body = &tb.body;
        if let Some(pn) = body.first_of(0, k::PARAMS) {
            let mut idx = 0;
            for c in body.children(pn) {
                if body.kind[c as usize] == k::ATTR {
                    continue;
                }
                let (pl, t) = (*pls.get(idx).ok_or(bail!())?, *pts.get(idx).ok_or(bail!())?);
                idx += 1;
                if self.nk(c) == k::SELF_PARAM {
                    self.bind_param(c, pl, t)?;
                } else {
                    let pat = self.kid(c, 0)?;
                    self.bind_param(pat, pl, t)?;
                }
            }
        }
        let block = body.children(0).filter(|&c| body.kind[c as usize] == k::E_BLOCK).last().ok_or(bail!())?;
        let v = self.expr_t(block)?;
        self.emit_return(Some(v))?;
        self.ins(op::FIN_TRAP, &[], 0)?;
        self.ins(op::FIN_END, &[], 0)?;
        Ok(())
    }

    /// `Fx::incoming`: the parameters' IR types (after an sret pointer), then each parameter's place.
    fn incoming(&mut self, tys: &[u32], ret: u32) -> B<Vec<u32>> {
        let rabi = Self::abi(self.tl(ret)?.size);
        let mut irtys: Vec<u32> = Vec::with_capacity(tys.len() + 1);
        if rabi == 3 {
            irtys.push(TY_PTR as u32);
        }
        let mut abis = Vec::with_capacity(tys.len());
        for &t in tys {
            let a = Self::abi(self.tl(t)?.size);
            abis.push(a);
            match a {
                0 => {}
                1 => irtys.push(TY_I64 as u32),
                2 => irtys.push(TY_I128 as u32),
                _ => irtys.push(TY_PTR as u32),
            }
        }
        if irtys.len() > twin::MAX_PARAMS {
            return Err(bail!());
        }
        self.budget(16 * irtys.len() as u32)?;
        self.p.ins2(op::PARAMS, &[irtys.len() as u32, (rabi == 3) as u32], &irtys);
        let mut si = (rabi == 3) as u32;
        let mut out = Vec::with_capacity(tys.len());
        for &a in &abis {
            out.push(self.ins(op::PARAM_PL, &[si, a], 8)?);
            if a != 0 {
                si += 1;
            }
        }
        Ok(out)
    }

    /// `Fx::bind_param` for a plain binding (anything else stops the walk).
    fn bind_param(&mut self, pat: u32, pl: u32, t: u32) -> B<()> {
        let nk = self.nk(pat);
        let simple = nk == k::SELF_PARAM
            || (nk == k::PAT_IDENT && self.tb.body.res[pat as usize] == 0 && self.fl(pat) & k::F_HAS_SUB == 0);
        if simple && (nk == k::SELF_PARAM || self.binding_mode(pat, t)? == 0) {
            self.sc.locals.insert(pat, (pl, t));
            if self.cx.needs_drop(t) {
                return Err(bail!());
            }
            return Ok(());
        }
        Err(bail!())
    }

    fn binding_mode(&mut self, node: u32, t: u32) -> B<u8> {
        let bt = self.tb.ty[node as usize];
        if bt == 0 {
            return Ok(0);
        }
        let bt = self.mono(bt)?;
        if bt == t {
            return Ok(0);
        }
        match self.cx.tkind(bt) {
            tk::REF if self.cx.pointee(bt) == Some(t) => Ok(1),
            tk::REF_MUT if self.cx.pointee(bt) == Some(t) => Ok(2),
            _ => Ok(0),
        }
    }

    fn binding_root(&self, node: u32) -> u32 {
        let al = &self.tb.body.alias;
        let mut d = node;
        for _ in 0..al.len() {
            match al.get(d as usize) {
                Some(&a) if a != concorde_check::ast::NONE => d = a,
                _ => break,
            }
        }
        d
    }

    // Values and places (`expr.rs`).

    fn is_place(&self, n: u32) -> bool {
        match self.nk(n) {
            k::E_FIELD_INIT if self.tb.body.children(n).any(|c| self.nk(c) != k::ATTR) => false,
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                match res::class(r) {
                    res::LOCAL => true,
                    res::DEF => self.cx.w.kind(res::payload(r)) == dk::STATIC,
                    _ => false,
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX => true,
            k::E_UNARY => self.fl(n) & 3 == k::U_DEREF,
            k::E_PAREN => self.kid(n, 0).is_ok_and(|c| self.is_place(c)),
            _ => false,
        }
    }

    fn raw_state(&mut self, n: u32) -> B<Sv> {
        if self.is_place(n) {
            self.place_raw(n)
        } else {
            let t = self.nty(n)?;
            let i = self.expr_raw(n)?;
            Ok(Sv { i, t, place: false })
        }
    }

    fn adjusted(&mut self, n: u32) -> B<Sv> {
        let tb = self.tb;
        let mut st = self.raw_state(n)?;
        if let Some(adjs) = tb.adj.get(&n) {
            for a in adjs {
                st = self.apply_adj(st, *a, n)?;
            }
        }
        Ok(st)
    }

    fn apply_adj(&mut self, st: Sv, a: Adj, n: u32) -> B<Sv> {
        match a {
            Adj::Deref { overloaded: false } => {
                if self.cx.tkind(st.t) == tk::ARRAY {
                    return Ok(st);
                }
                if self.cx.box_inner(st.t).is_some() {
                    return Err(bail!());
                }
                let v = self.state_value(st, None)?;
                let Some(pt) = self.cx.pointee(v.t) else { return Err(bail!()) };
                self.deref_place(v, pt)
            }
            Adj::Borrow { mutable } => {
                let pl = self.make_place(st)?;
                let rt = self.cx.tcx().mk(if mutable { tk::REF_MUT } else { tk::REF }, pl.t, 0);
                let i = self.ins(op::BORROW, &[pl.i], 72)?;
                Ok(Sv { i, t: rt, place: false })
            }
            Adj::MutToConst => {
                let v = self.state_value(st, None)?;
                let tgt = match self.tb.coerce_to.get(&n).copied() {
                    Some(x) => self.mono(x)?,
                    None => v.t,
                };
                Ok(Sv { i: v.i, t: tgt, place: false })
            }
            Adj::NeverToAny => {
                let tgt = match self.tb.coerce_to.get(&n).copied() {
                    Some(x) => self.mono(x)?,
                    None => ty::UNIT,
                };
                let l = self.tl(tgt)?;
                let i = self.ins(op::UNDEF, &[l.size, l.align, l.sc], 64)?;
                Ok(Sv { i, t: tgt, place: false })
            }
            _ => Err(bail!()),
        }
    }

    /// `Fx::ptr_parts` of a pointer value of type `v.t`, as the place it points to (of type `pt`).
    fn deref_place(&mut self, v: Sv, pt: u32) -> B<Sv> {
        let fat = self.cx.is_fat(v.t);
        let i = self.ins(op::DEREF, &[v.i, fat as u32], 64)?;
        Ok(Sv { i, t: pt, place: true })
    }

    fn make_place(&mut self, st: Sv) -> B<Sv> {
        if st.place {
            return Ok(st);
        }
        let l = self.tl(st.t)?;
        let i = self.ins(op::V_PLACE, &[st.i, l.size, l.align], 48)?;
        if self.cx.needs_drop(st.t) {
            return Err(bail!());
        }
        Ok(Sv { i, t: st.t, place: true })
    }

    fn state_value(&mut self, st: Sv, origin: Option<u32>) -> B<Sv> {
        if !st.place {
            return Ok(st);
        }
        let l = self.tl(st.t)?;
        if self.cx.needs_drop(st.t) && origin.is_some() {
            return Err(bail!());
        }
        let i = self.ins(op::LOAD_V, &[st.i, l.size, l.sc], 32)?;
        Ok(Sv { i, t: st.t, place: false })
    }

    pub fn expr_t(&mut self, n: u32) -> B<Sv> {
        let st = self.adjusted(n)?;
        self.state_value(st, Some(n))
    }

    fn place_raw(&mut self, n: u32) -> B<Sv> {
        match self.nk(n) {
            k::E_PAREN => {
                let c = self.kid(n, 0)?;
                let st = self.adjusted(c)?;
                self.make_place(st)
            }
            k::E_PATH | k::E_FIELD_INIT => {
                let r = self.tb.body.res[n as usize];
                if res::class(r) != res::LOCAL {
                    return Err(bail!());
                }
                let var = self.binding_root(res::payload(r));
                let &(i, t) = self.sc.locals.get(&var).ok_or(bail!())?;
                Ok(Sv { i, t, place: true })
            }
            _ => Err(bail!()),
        }
    }
}
