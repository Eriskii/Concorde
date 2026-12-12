//! The resolve walk: one instance's typed body to a flat program (`prog.rs`), on the CPU, for the constructs the flat
//! path covers. It walks the body exactly as the lowerer does (`item.rs`, `expr*.rs`, `stmt.rs`, `call.rs`, `adt.rs`,
//! `panic.rs`, `caller.rs`) and makes the same queries of the world in the same order (types, layouts, drop needs,
//! instances, function ids, data and locations), so its effects on the shard's state are the lowerer's. Where the
//! lowerer would emit ops it appends instructions; where it would take a path the flat path does not cover, the walk
//! stops (`Bail`) before anything the lowerer would not have done, and the lowerer lowers the instance from the start:
//! what the walk did is then a prefix of what the lowerer does.
//!
//! `expr.rs`: values, places, adjustments, literals, paths, references. `call.rs`: calls, constructors, caller
//! locations, the panic blocks. `ops.rs`: operators and casts. `ctl.rs`: blocks, `if`, statements, return.

mod call;
mod ctl;
mod expr;
mod intr;
mod ops;

use super::prog::{NO_SC, NONE, Prog, op};
use super::twin;
use crate::cx::Cx;
use crate::inst::{Key, kind};
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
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

/// An operand of a micro-op: an instruction's slot (or block id), or a literal word.
#[derive(Clone, Copy)]
pub enum O {
    I(u32),
    L(u32),
}

/// A check's cold block, emitted at the end (`panic.rs`): the block, the lang item under `core::panicking`, its
/// `usize` arguments and the site.
pub struct PanicSite {
    blk: u32,
    lang: &'static str,
    args: Vec<u32>,
    site: u32,
}

/// Bytes of narrow slots a function may allocate before some could fall out of direct reach (4 KiB, less the
/// outgoing-argument area); the walk counts an upper bound per instruction and stops beyond it.
const SLOT_BUDGET: u32 = 4096 - 192 - 64;

/// Per-shard scratch the walk reuses from one function to the next.
#[derive(Default)]
pub struct Scratch {
    pub locals: FxMap<u32, (u32, u32)>,
    pub tmemo: FxMap<u32, u32>,
    pub stencils: Option<StencilCheck>,
    /// The kind of value each instruction of the function makes (`vk`).
    pub kinds: Vec<u8>,
    /// `Cx::mono(t, [])` by `t`, across the shard's functions: for an instance without generic arguments it depends on
    /// `t` alone (the lowerer memoizes it per function).
    pub mono0: FxMap<u32, u32>,
    /// The data offset of the `Location` of each source byte asked for (`Cx::location_data` of its line and column).
    pub locs: FxMap<u32, u32>,
}

/// Kinds of values (what emission's descriptors will be): nothing, zero-sized, a scalar, a place (with its metadata).
mod vk {
    pub const EMPTY: u8 = 0;
    pub const ZST: u8 = 1;
    pub const SC: u8 = 2;
    pub const PL: u8 = 3;
    pub const META: u8 = 4;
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
    /// The body node whose code is being emitted (`Fx::site`).
    pub site: u32,
    pub panics: Vec<PanicSite>,
    /// The incoming `&'static Location` of a `#[track_caller]` instance (the instruction holding it).
    pub caller_loc: Option<u32>,
    /// A const or static initializer (`Fx::promote`).
    pub promote: bool,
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
        k::E_UNARY,
        k::E_BINARY,
        k::E_CAST,
        k::E_FIELD,
        k::E_TUPLE_FIELD,
        k::E_IF,
        k::E_REF,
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
        let kind = self.value_kind(opc, w)?;
        self.sc.kinds.push(kind);
        Ok(self.p.ins(opc, w))
    }

    /// The kind of value instruction `opc` makes (`vk`), as emission derives it from its operands' kinds; where the
    /// lowerer fails on its operands' values (a fat pointer not in memory, a scalar wanted from a zero-sized value),
    /// the walk stops, and the lowerer makes the function the stub it makes.
    fn value_kind(&self, opc: u32, w: &[u32]) -> B<u8> {
        let k = |i: usize| self.sc.kinds.get(w[i] as usize).copied().unwrap_or(vk::EMPTY);
        Ok(match opc {
            op::PARAM_PL | op::OBJ | op::V_PLACE | op::FAT => vk::PL,
            op::CONST | op::TMP | op::LD | op::GADDR | op::PAIR | op::FLAG | op::INT_CONV => vk::SC,
            op::SC => {
                if k(0) == vk::ZST {
                    return Err(bail!());
                }
                vk::SC
            }
            op::LOAD_V | op::UNDEF => {
                let (size, sc) = if opc == op::LOAD_V { (w[1], w[2]) } else { (w[0], w[2]) };
                if size == 0 {
                    vk::ZST
                } else if sc != NO_SC {
                    vk::SC
                } else if opc == op::LOAD_V {
                    k(0)
                } else {
                    vk::PL
                }
            }
            op::BORROW => {
                if k(0) & vk::META != 0 {
                    vk::PL
                } else {
                    vk::SC
                }
            }
            op::DEREF => {
                let x = k(0);
                if w[1] != 0 {
                    if x & 3 != vk::PL {
                        return Err(bail!());
                    }
                    vk::PL | vk::META
                } else {
                    if x == vk::ZST {
                        return Err(bail!());
                    }
                    vk::PL
                }
            }
            op::FIELD => vk::PL | if w[2] != 0 { k(0) & vk::META } else { 0 },
            op::META => vk::SC,
            op::CALL | op::CALL_IND => {
                let n = w[5] as usize;
                for j in 0..n {
                    if matches!(Self::abi(w[7 + 3 * j]), 1 | 2) && k(6 + 3 * j) == vk::ZST {
                        return Err(bail!());
                    }
                }
                match (w[4] != 0, Self::abi(w[1])) {
                    (true, _) | (_, 0) => vk::ZST,
                    (_, 3) => vk::PL,
                    _ if w[3] != NO_SC => vk::SC,
                    _ => vk::PL,
                }
            }
            op::ZST => vk::ZST,
            _ => vk::EMPTY,
        })
    }

    fn mono(&mut self, t: u32) -> B<u32> {
        let memo = if self.args.is_empty() { &mut self.sc.mono0 } else { &mut self.sc.tmemo };
        if let Some(&r) = memo.get(&t) {
            return Ok(r);
        }
        let r = self.cx.mono(t, self.args).map_err(|_| bail!())?;
        let memo = if self.args.is_empty() { &mut self.sc.mono0 } else { &mut self.sc.tmemo };
        memo.insert(t, r);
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

    // `FuncBuilder` and the `Fx` helpers over it, as micro-instructions.

    /// `Fx::konst` (not 128-bit).
    fn konst(&mut self, ty: u8, v: u64) -> B<u32> {
        if ty == TY_I128 {
            return Err(bail!());
        }
        self.ins(op::CONST, &[ty as u32, v as u32, (v >> 32) as u32], 16)
    }

    fn tmp(&mut self, ty: u8) -> B<u32> {
        self.ins(op::TMP, &[ty as u32], 16)
    }

    /// `FuncBuilder::op`; an op without a stencil stops the walk (the lowerer makes that function a stub).
    fn op(&mut self, code: u8, ty: u8, flags: u16, d: O, a: O, b: O) -> B<()> {
        let lit = |o: O| if let O::L(x) = o { x } else { 0 };
        let probe = Op { code, ty, flags, d: lit(d), a: lit(a), b: lit(b) };
        if !matches!(code, OP_CONST | OP_COPYN | OP_MEMCPY)
            && self.sc.stencils.get_or_insert_with(StencilCheck::new).first_missing(&[probe]).is_some()
        {
            return Err(bail!());
        }
        let (mut w, mut mask) = ([code as u32, ty as u32, flags as u32, 0, 0, 0, 0], 0);
        for (j, o) in [d, a, b].into_iter().enumerate() {
            w[3 + j] = match o {
                O::I(i) => {
                    mask |= 1 << j;
                    i
                }
                O::L(x) => x,
            };
        }
        w[6] = mask;
        self.ins(op::OP, &w, 0)?;
        Ok(())
    }

    /// `d = a <code> b` into a fresh slot of `ty` (`bin_new`).
    fn bin_new(&mut self, code: u8, ty: u8, a: u32, b: u32) -> B<u32> {
        let d = self.tmp(ty)?;
        self.op(code, ty, 0, O::I(d), O::I(a), O::I(b))?;
        Ok(d)
    }

    fn copy(&mut self, ty: u8, d: u32, a: u32) -> B<()> {
        self.op(OP_COPY, ty, 0, O::I(d), O::I(a), O::L(0))
    }

    fn new_block(&mut self) -> B<u32> {
        self.ins(op::BLK, &[], 0)
    }

    fn place(&mut self, b: u32) -> B<()> {
        self.ins(op::PLACE, &[b], 0).map(|_| ())
    }

    fn goto(&mut self, b: u32) -> B<()> {
        self.ins(op::GOTO, &[b], 0).map(|_| ())
    }

    fn enter(&mut self, b: u32) -> B<()> {
        self.ins(op::ENTER, &[b], 0).map(|_| ())
    }

    fn jmp_cmp(&mut self, code: u8, ty: u8, a: u32, b: u32, target: u32) -> B<()> {
        self.op(code, ty, 0, O::I(target), O::I(a), O::I(b))
    }

    fn jmp_nz(&mut self, c: u32, target: u32) -> B<()> {
        self.op(OP_JMPNZ, TY_I8, 0, O::L(0), O::I(c), O::I(target))
    }

    fn jmp_z(&mut self, c: u32, target: u32) -> B<()> {
        self.op(OP_JMPZ, TY_I8, 0, O::L(0), O::I(c), O::I(target))
    }

    /// `if c goto t else goto f`, then a fresh block (`Fx::branch`).
    fn branch(&mut self, c: u32, t: u32, f: u32) -> B<()> {
        self.jmp_nz(c, t)?;
        self.op(OP_BR, TY_I8, 0, O::L(0), O::I(f), O::L(0))?;
        self.ins(op::BLOCK, &[], 0).map(|_| ())
    }

    fn ld(&mut self, p: u32, ty: u8) -> B<u32> {
        self.ins(op::LD, &[p, ty as u32], 32)
    }

    fn st(&mut self, p: u32, ty: u8, v: u32) -> B<()> {
        self.ins(op::ST, &[p, ty as u32, v], 16).map(|_| ())
    }

    /// `Fx::sc`: the scalar slot of a value of IR type `ty`.
    fn sc(&mut self, v: u32, ty: u32) -> B<u32> {
        self.ins(op::SC, &[v, ty], 32)
    }

    // Functions.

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
        sc.kinds.clear();
        let mut fb = Fb {
            cx,
            m,
            tb: &tb,
            args: &key.args,
            p,
            sc,
            ret_ty: 0,
            slots: 0,
            site: NONE,
            panics: vec![],
            caller_loc: None,
            promote: false,
        };
        fb.lower_item(key.def)
    }

    fn lower_item(&mut self, def: u32) -> B<()> {
        let tb = self.tb;
        self.promote = matches!(self.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST | dk::STATIC);
        let ret = self.mono(tb.ret)?;
        self.ret_ty = ret;
        let mut pts = Vec::with_capacity(tb.params.len() + 1);
        for &pt in &tb.params {
            pts.push(self.mono(pt)?);
        }
        // `#[track_caller]`: the caller's `&'static Location` comes last.
        let tracks = self.cx.track_caller(def);
        if tracks {
            pts.push(self.cx.loc_ref_ty().map_err(|_| bail!())?);
        }
        let pls = self.incoming(&pts, ret)?;
        if tracks {
            let p = self.ld(*pls.last().ok_or(bail!())?, TY_PTR)?;
            self.caller_loc = Some(p);
        }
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
        self.finish()
    }

    /// `Fx::finish`: the panic blocks of the checks, then the init block and the frame.
    fn finish(&mut self) -> B<()> {
        self.ins(op::FIN_TRAP, &[], 0)?;
        self.emit_panics()?;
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
        self.sc.kinds.push(vk::EMPTY);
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
}
