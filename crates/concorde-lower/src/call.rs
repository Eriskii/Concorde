//! Calls: argument marshalling under the internal ABI, instance resolution, direct, indirect, virtual and C calls.

use crate::R;
use crate::abi::{ArgAbi, RetAbi};
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::{Key, kind};
use crate::place::tsize;
use concorde_check::ast::k;
use concorde_codegen::ir::{FuncId, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty as tyc};
use concorde_ty::solve_cpu::Instance;

pub enum Target {
    Direct(FuncId),
    Indirect(Slot),
}

/// Target of a platform C ABI call (external GOT import, direct local `extern "C"` fn, or indirect `extern "C" fn` ptr).
pub enum CTarget {
    Import(concorde_codegen::ir::Import),
    Direct(FuncId),
    Indirect(Slot),
}

/// Stack-backed small argument list (`<= 8` entries inline, spilling to `Vec` only on >8-arg calls) avoiding a heap
/// allocation per call site across `concorde-lower`.
enum SmallArgs {
    Inline { buf: [(u8, Slot); 8], len: usize },
    Heap(Vec<(u8, Slot)>),
}

impl SmallArgs {
    #[inline]
    fn new() -> Self {
        Self::Inline { buf: [(0, 0); 8], len: 0 }
    }

    #[inline]
    fn push(&mut self, item: (u8, Slot)) {
        match self {
            Self::Inline { buf, len } if *len < 8 => {
                buf[*len] = item;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity(16);
                v.extend_from_slice(&buf[..*len]);
                v.push(item);
                *self = Self::Heap(v);
            }
            Self::Heap(v) => v.push(item),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(u8, Slot)] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

fn fr_pl(s: Slot) -> Pl {
    Pl { b: Base::Fr(s), off: 0, meta: None }
}

fn narrow_ty(sz: u32) -> u8 {
    match sz {
        1 => TY_I8,
        2 => TY_I16,
        _ => TY_I32,
    }
}

impl Fx<'_, '_, '_> {
    fn zext_load_into(&mut self, p: Pl, sz: u32, dst: Slot) {
        let ty = narrow_ty(sz);
        let s = self.ld(p, ty);
        self.b.op(OP_ZEXT, TY_I64, ty as u16, dst, s, 0);
    }

    /// An 8-byte word holding the bytes of `v` (of `size` bytes), for the first argument register class.
    pub(crate) fn word(&mut self, v: V, size: u32) -> R<Slot> {
        match v {
            V::Sc(s, ty) if size == 8 && ty != TY_I128 => Ok(s),
            V::Sc(s, ty) if matches!(ty, TY_I8 | TY_I16 | TY_I32) => {
                // Single `OP_ZEXT`: avoids 8B zero-init + partial-width store stall and keeps `w` unpoisoned.
                let w = self.tmp(TY_I64);
                self.b.op(OP_ZEXT, TY_I64, ty as u16, w, s, 0);
                Ok(w)
            }
            V::Sc(s, ty) => {
                let w = self.tmp(TY_I64);
                let z = self.konst(TY_I64, 0);
                self.b.copy(TY_I64, w, z);
                // Through `st`: a narrow value has a shorter direct reach than the word slot it goes into.
                self.st(fr_pl(w), ty, s);
                Ok(w)
            }
            V::Mem(p) => {
                let w = self.tmp(TY_I64);
                match size {
                    8 => {
                        self.ld_into(p, TY_I64, w);
                    }
                    1 | 2 | 4 => self.zext_load_into(p, size, w),
                    _ => {
                        if size < 8 {
                            let z = self.konst(TY_I64, 0);
                            self.b.copy(TY_I64, w, z);
                        }
                        self.copy(fr_pl(w), p, size);
                    }
                }
                Ok(w)
            }
            V::Zst => Err("word of a ZST".into()),
        }
    }

    pub(crate) fn dword(&mut self, v: V, size: u32) -> R<Slot> {
        match v {
            V::Sc(s, TY_I128) => Ok(s),
            V::Mem(p) if matches!(size, 9 | 10 | 12 | 16) => {
                let w = self.tmp(TY_I128);
                self.ld_into(p, TY_I64, w);
                if size == 16 {
                    self.ld_into(p.at(8), TY_I64, w + 8);
                } else {
                    self.zext_load_into(p.at(8), size - 8, w + 8);
                }
                Ok(w)
            }
            _ => {
                let w = self.tmp(TY_I128);
                if size < 16 {
                    let z = self.konst(TY_I64, 0);
                    self.b.copy(TY_I64, w, z);
                    self.b.copy(TY_I64, w + 8, z);
                }
                match v {
                    V::Sc(s, ty) => self.st(fr_pl(w), ty, s),
                    V::Mem(p) => self.copy(fr_pl(w), p, size),
                    V::Zst => return Err("dword of a ZST".into()),
                }
                Ok(w)
            }
        }
    }

    /// Stages a `17..=64B` value into `n_words` (`3..=8`) fresh `TY_I64` frame slots for `x0..=x7` return/arg passing
    /// (`OP_ARG 0..n_words` + `OP_RET` / `OP_CALL`), zero-extending any partial final word so upper bytes are
    /// deterministic and subsequent `drop_live()` cannot clobber the staged return words.
    pub(crate) fn stage_ret_words(&mut self, v: V, size: u32, n_words: usize) -> R<[Slot; 8]> {
        debug_assert!(matches!(n_words, 3..=8) && size > 16 && size <= (n_words as u32) * 8);
        let mut ws = [0 as Slot; 8];
        for w in &mut ws[..n_words] {
            *w = self.tmp(TY_I64);
        }
        match v {
            V::Mem(p) => {
                let last = n_words - 1;
                for (k, &w) in ws[..last].iter().enumerate() {
                    self.ld_into(p.at((k as u32) * 8), TY_I64, w);
                }
                let rem = size - (last as u32) * 8;
                let tail_p = p.at((last as u32) * 8);
                match rem {
                    8 => {
                        self.ld_into(tail_p, TY_I64, ws[last]);
                    }
                    1 | 2 | 4 => self.zext_load_into(tail_p, rem, ws[last]),
                    _ => {
                        let z = self.konst(TY_I64, 0);
                        self.b.copy(TY_I64, ws[last], z);
                        self.copy(fr_pl(ws[last]), tail_p, rem);
                    }
                }
                Ok(ws)
            }
            V::Sc(s, ty) => {
                let bytes = (n_words as u32) * 8;
                let tmp = self.b.slot_bytes(bytes, 8);
                self.fr_top = self.fr_top.max(tmp.saturating_add(bytes));
                let z = self.konst(TY_I64, 0);
                for k in 0..n_words as u32 {
                    self.b.copy(TY_I64, tmp + k * 8, z);
                }
                self.st(fr_pl(tmp), ty, s);
                for (k, &w) in ws[..n_words].iter().enumerate() {
                    self.b.copy(TY_I64, w, tmp + (k as u32) * 8);
                }
                Ok(ws)
            }
            V::Zst => Err("multi-word return of a ZST".into()),
        }
    }

    fn call_target(&mut self, target: Target, args: &[(u8, Slot)], rty: Option<u8>, padded: bool) -> Option<Slot> {
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        let out_args = crate::fx::effective_out_args(self.cx);
        match (target, padded) {
            (Target::Direct(f), true) => {
                self.with_pad(|b| crate::abi::emit_call_for_limit(b, is_x86, out_args, f, args, rty))
            }
            (Target::Indirect(p), true) => {
                self.with_pad(|b| crate::abi::emit_call_ind_for_limit(b, is_x86, out_args, p, args, rty))
            }
            (Target::Direct(f), false) => {
                crate::abi::emit_call_for_limit(&mut self.b, is_x86, out_args, f, args, rty)
            }
            (Target::Indirect(p), false) => {
                crate::abi::emit_call_ind_for_limit(&mut self.b, is_x86, out_args, p, args, rty)
            }
        }
    }

    fn note_arg_objs(&mut self, arg_objs: &[u32]) {
        if self.colouring() {
            for &o in arg_objs {
                self.coro_event(crate::coro_live::EV_USE, o);
            }
        }
    }

    /// Marshals `vals` (value, type) and calls `target`; returns the result of type `ret`.
    pub fn emit_call(&mut self, target: Target, vals: &[(V, u32)], ret: u32) -> R<V> {
        let mask = if self.cx.fast_reg_arg() { u16::MAX } else { 0 };
        self.emit_call_with_mask(target, vals, ret, mask, 8)
    }

    /// Like [`Fx::emit_call`], enabling `ArgAbi::{W24, W32}` selectively for parameter index `i < 16` when bit `i`
    /// is set in `fast_mask` (and `!needs_drop(t)` in selective mode), capped at `fast_max_gprs` GPRs.
    pub fn emit_call_with_mask(
        &mut self,
        target: Target,
        vals: &[(V, u32)],
        ret: u32,
        fast_mask: u16,
        fast_max_gprs: u32,
    ) -> R<V> {
        let rtl = self.tl(ret)?;
        let rabi = self.ret_abi_of(&rtl);
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        // The call of a `become` (taken first: the drops below make calls of their own).
        let tail = self.become_call.is_some() && self.become_call == self.cur_call;
        if tail {
            self.become_call = None;
        }
        let mut args = SmallArgs::new();
        let mut arg_objs: Vec<u32> = vec![];
        let mut next_gpr = 0u32;
        let rpl = if tail && rabi == RetAbi::Ind && let Some(sret) = self.sret {
            args.push((TY_PTR, sret));
            next_gpr = 1;
            None
        } else if rabi == RetAbi::Ind {
            let p = match self.sret_dst {
                Some((t, d)) if t == ret => {
                    self.sret_dst = None;
                    d
                }
                _ => self.obj(rtl.size, rtl.align),
            };
            let wk = self.write_kind(p, rtl.size);
            args.push((TY_PTR, self.addr_as(p, wk)));
            next_gpr = 1;
            if let Base::Obj(o) = p.b {
                arg_objs.push(o);
            }
            Some(p)
        } else {
            None
        };
        let mut any_ind_arg = false;
        for (i, &(v, t)) in vals.iter().enumerate() {
            let tl = self.tl(t)?;
            let fast_arg = if fast_mask == u16::MAX {
                true
            } else {
                i < 16 && ((fast_mask >> i) & 1) != 0 && !self.cx.needs_drop(t)
            };
            let aabi = ArgAbi::next_for_size_capped(tl.size, fast_arg, is_x86, fast_max_gprs, &mut next_gpr);
            match aabi {
                ArgAbi::Zst => {}
                ArgAbi::W8 => {
                    let w = if !tail
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let Base::Fr(o) = p.b
                        && tl.size == 8
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + 8 <= crate::place::reach(TY_I64)
                    {
                        o + p.off
                    } else {
                        self.word(v, tl.size)?
                    };
                    args.push((TY_I64, w));
                }
                ArgAbi::W16 => {
                    let w = if !tail
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let Base::Fr(o) = p.b
                        && tl.size == 16
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + 16 <= crate::place::reach(TY_I64)
                    {
                        o + p.off
                    } else {
                        self.dword(v, tl.size)?
                    };
                    args.push((TY_I128, w));
                }
                ArgAbi::W24 | ArgAbi::W32 | ArgAbi::W40 | ArgAbi::W48 => {
                    if let V::Mem(q) = v
                        && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
                    {
                        self.built_args.swap_remove(i);
                    }
                    let n = aabi.reg_words() as usize;
                    if !tail
                        && let V::Mem(p) = v
                        && p.meta.is_none()
                        && let Base::Fr(o) = p.b
                        && tl.size == (n as u32) * 8
                        && (o + p.off).is_multiple_of(8)
                        && o + p.off + tl.size <= crate::place::reach(TY_I64)
                    {
                        let slot = o + p.off;
                        for k in 0..n as u32 {
                            args.push((TY_I64, slot + 8 * k));
                        }
                    } else {
                        let ws = self.stage_ret_words(v, tl.size, n)?;
                        for &w in &ws[..n] {
                            args.push((TY_I64, w));
                        }
                    }
                }
                ArgAbi::Ind => {
                    any_ind_arg = true;
                    // Reuse an argument `eval_args` already built in its own object; else copy into one.
                    let p = if let V::Mem(q) = v
                        && let Some(i) = self.built_args.iter().position(|&b| crate::expr::same_pl(b, q))
                    {
                        self.built_args.swap_remove(i);
                        q
                    } else {
                        let p = self.obj(tl.size, tl.align);
                        self.store_v(p, v, &tl);
                        p
                    };
                    args.push((TY_PTR, self.addr_as(p, crate::coro_live::EV_USE)));
                    if let Base::Obj(o) = p.b {
                        arg_objs.push(o);
                    }
                }
            }
        }
        let args = args.as_slice();
        for (i, a) in args.iter().enumerate() {
            if a.0 != TY_I8 && a.1 % tsize(a.0).min(8) != 0 {
                return Err(format!(
                    "misaligned call argument {i} (slot {}, ir type {}) of value {:?} type {}",
                    a.1, a.0, vals.get(i), vals.get(i).map(|v| self.cx.show(v.1)).unwrap_or_default()
                ));
            }
        }
        if tail {
            return self.tail_call(target, args, any_ind_arg, ret, rpl, &arg_objs);
        }
        let rty = match rabi {
            RetAbi::W8 => Some(match rtl.sc {
                Some(ty) if matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) => ty,
                _ => TY_I64,
            }),
            RetAbi::W16 => Some(TY_I128),
            _ => None,
        };
        // Forward GPR scalar call results directly into an alias-free `Base::Fr` destination slot, and forward exact
        // 8B (`W8` non-scalar) / 16B (`W16`) / 24..=48B (`W24..=W48`) aggregate returns directly into an 8B-aligned
        // `Base::Fr` `sret_dst` to avoid temp slot + copies.
        let direct_sc = if rabi == RetAbi::W8
            && let Some(ty) = rtl.sc
            && matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
            && let Some((t, s)) = self.sc_call_dst
            && t == ret
            && s.is_multiple_of(tsize(ty))
            && s + tsize(ty) <= crate::place::reach(ty)
        {
            self.sc_call_dst = None;
            Some((s, ty))
        } else {
            None
        };
        let direct_agg = if direct_sc.is_none()
            && (matches!(rabi, RetAbi::W8 | RetAbi::W16) || rabi.is_multi_word())
            && rtl.sc.is_none()
            && let Some((t, d)) = self.sret_dst
            && t == ret
            && d.meta.is_none()
            && let Base::Fr(o) = d.b
        {
            let slot = o + d.off;
            let n_words = rabi.words();
            let exact_sz = n_words * 8;
            if rtl.size == exact_sz
                && slot.is_multiple_of(8)
                && slot + exact_sz <= crate::place::reach(TY_I64)
            {
                self.sret_dst = None;
                Some((d, slot, n_words))
            } else {
                None
            }
        } else {
            None
        };
        let from = self.b.m.n_ops;
        let r = if let Some((ds, ty)) = direct_sc {
            self.call_target(target, args, None, true);
            self.b.op(OP_RETVAL, ty, 0, ds, 0, 0);
            Some(ds)
        } else if let Some((_, slot, n_words)) = direct_agg {
            self.call_target(target, args, None, true);
            for k in 0..n_words {
                self.b.op(OP_RETVAL, TY_I64, k as u16, slot + 8 * k, 0, 0);
            }
            Some(slot)
        } else if rabi.is_multi_word() {
            let n_words = rabi.words();
            let bytes = n_words * 8;
            let slot = self.b.slot_bytes(bytes, 8);
            self.fr_top = self.fr_top.max(slot.saturating_add(bytes));
            self.call_target(target, args, None, true);
            for k in 0..n_words {
                self.b.op(OP_RETVAL, TY_I64, k as u16, slot + 8 * k, 0, 0);
            }
            Some(slot)
        } else {
            self.call_target(target, args, rty, true)
        };
        if let Some(s) = r {
            self.note_words(from, s, &rtl);
        }
        self.note_arg_objs(&arg_objs);
        if self.cx.tkind(ret) == tk::NEVER {
            self.b.trap();
            self.b.block();
            return Ok(V::Zst);
        }
        if let Some((d, _, _)) = direct_agg {
            return Ok(V::Mem(d));
        }
        Ok(match (rabi, r) {
            (RetAbi::Zst, _) => V::Zst,
            (RetAbi::Ind, _) => V::Mem(rpl.unwrap()),
            (RetAbi::W24 | RetAbi::W32 | RetAbi::W40 | RetAbi::W48 | RetAbi::W56 | RetAbi::W64, Some(s)) => {
                V::Mem(fr_pl(s))
            }
            (RetAbi::W8 | RetAbi::W16, Some(s)) => match rtl.sc {
                // Word-sized result slot: a narrower value outside its direct reach moves to a slot of its own.
                Some(ty) if tsize(ty) < 8 && s + tsize(ty) > crate::place::reach(ty) => {
                    V::Sc(self.ld(fr_pl(s), ty), ty)
                }
                Some(ty) => V::Sc(s, ty),
                None => V::Mem(fr_pl(s)),
            },
            _ => V::Zst,
        })
    }

    /// `become f(..)` with arguments marshalled: drop live locals/temps, then `TailCall` (or ordinary call + return
    /// when any argument or the result lives in this frame).
    fn tail_call(
        &mut self,
        target: Target,
        args: &[(u8, Slot)],
        any_ind_arg: bool,
        ret: u32,
        rpl: Option<Pl>,
        arg_objs: &[u32],
    ) -> R<V> {
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        let tys: Vec<u8> = args.iter().map(|a| a.0).collect();
        let in_frame = rpl.is_some() || crate::abi::arg_places_for(is_x86, &tys).1 > 0 || any_ind_arg;
        self.drop_live()?;
        if !in_frame {
            match target {
                Target::Direct(f) => crate::abi::emit_tail_call_for(&mut self.b, is_x86, f, args),
                Target::Indirect(p) => crate::abi::emit_tail_call_ind_for(&mut self.b, is_x86, p, args),
            }
            self.b.block();
            return self.undef(ret);
        }
        let rtl = self.tl(ret)?;
        let rabi = self.ret_abi_of(&rtl);
        let rty = match rabi {
            RetAbi::W8 => Some(TY_I64),
            RetAbi::W16 => Some(TY_I128),
            _ => None,
        };
        let saved = self.unwind_override.replace(0);
        let r = if rabi.is_multi_word() {
            let n_words = rabi.words();
            let bytes = n_words * 8;
            let slot = self.b.slot_bytes(bytes, 8);
            self.fr_top = self.fr_top.max(slot.saturating_add(bytes));
            self.call_target(target, args, None, false);
            for k in 0..n_words {
                self.b.op(OP_RETVAL, TY_I64, k as u16, slot + 8 * k, 0, 0);
            }
            Some(slot)
        } else {
            self.call_target(target, args, rty, false)
        };
        self.unwind_override = saved;
        self.note_arg_objs(arg_objs);
        let v = match (rabi, r, rpl) {
            (RetAbi::Ind, _, Some(p)) => V::Mem(p),
            (
                RetAbi::W8 | RetAbi::W16 | RetAbi::W24 | RetAbi::W32 | RetAbi::W40 | RetAbi::W48 | RetAbi::W56 | RetAbi::W64,
                Some(s),
                _,
            ) => self.load_v(fr_pl(s), &rtl),
            _ => V::Zst,
        };
        self.emit_ret_value(Some((v, ret)), false)?;
        self.undef(ret)
    }

    pub fn call(&mut self, n: u32) -> R<V> {
        let saved = self.cur_call.replace(n);
        let r = self.call_node(n);
        self.cur_call = saved;
        r
    }

    fn call_node(&mut self, n: u32) -> R<V> {
        let kids = self.kids(n);
        let ret = self.nty(n)?;
        // Where `expr_dest` wants the result: the callee writes it there (`final_call`).
        let rdst = match self.dest {
            Some((m, _, _)) if m == n => {
                let size = self.tl(ret)?.size;
                self.take_dest(n, size)
            }
            _ => None,
        };
        if self.nk(n) == k::E_METHOD {
            let (def, args) = self.mono_callee(n)?.ok_or("method call without a callee")?;
            let mut seg = None;
            let mut arg_arr = [0u32; 8];
            let mut arg_len = 0usize;
            let mut arg_vec = Vec::new();
            for &c in kids.iter() {
                if self.nk(c) == k::PATH_SEG {
                    if seg.is_none() {
                        seg = Some(c);
                    }
                } else if arg_vec.is_empty() && arg_len < arg_arr.len() {
                    arg_arr[arg_len] = c;
                    arg_len += 1;
                } else {
                    if arg_vec.is_empty() {
                        arg_vec.reserve(kids.len());
                        arg_vec.extend_from_slice(&arg_arr[..arg_len]);
                    }
                    arg_vec.push(c);
                }
            }
            let argn: &[u32] = if arg_vec.is_empty() { &arg_arr[..arg_len] } else { &arg_vec };
            if let Some(v) = self.trait_info_of(def, &args, argn, ret)? {
                return Ok(v);
            }
            if let Some(v) = self.try_fast_string_fmt(def, &args, argn, ret, seg, rdst)? {
                return Ok(v);
            }
            let mut vals = self.eval_args(argn)?;
            self.maybe_splat(def, &args, &mut vals, true)?;
            // rustc's `fn_span` of a method call starts at the method name.
            if let Some(seg) = seg {
                self.site = seg;
            }
            return self.final_call(def, args, vals, ret, rdst);
        }
        let callee = kids[0];
        let ct = self.nty(callee)?;
        let argn = &kids[1..];
        match self.cx.tkind(ct) {
            tk::FN_DEF => {
                let e = self.cx.ent(ct);
                if let Some(v) = self.arch_call(e[1], argn, ret)? {
                    return Ok(v);
                }
                let mut args = self.cx.list(e[2]);
                let open = args.iter().any(|&c| {
                    c & concorde_ty::consts::CONST_TAG != 0
                        && self.cx.list(c & !concorde_ty::consts::CONST_TAG).first()
                            != Some(&concorde_ty::consts::ck::VALUE)
                });
                let mut rest_vec = Vec::new();
                let rest: &[u32] = if open {
                    let mut legacy = self.cx.legacy_const_generics(e[1]).unwrap_or_default();
                    if legacy.iter().any(|&p| p >= argn.len()) {
                        legacy.clear();
                    }
                    if !legacy.is_empty() {
                        self.legacy_const_args(&legacy, argn, &mut args)?;
                        rest_vec.extend(argn.iter().enumerate().filter(|(i, _)| !legacy.contains(i)).map(|(_, &a)| a));
                        &rest_vec
                    } else {
                        argn
                    }
                } else {
                    argn
                };
                if let Some(d) = rdst && matches!(self.cx.w.kind(e[1]), dk::STRUCT | dk::VARIANT) {
                    return self.ctor_into(e[1], ret, rest, d);
                }
                if rest.len() == 2
                    && self.cx.f.paths.get(e[1] as usize).is_some_and(|p| p.ends_with("intrinsics::write_box_via_move"))
                {
                    return self.write_box_via_move(rest);
                }
                if let Some(v) = self.try_fast_string_fmt(e[1], &args, rest, ret, None, rdst)? {
                    return Ok(v);
                }
                let mut vals = self.eval_args(rest)?;
                self.maybe_splat(e[1], &args, &mut vals, false)?;
                self.final_call(e[1], args, vals, ret, rdst)
            }
            tk::FN_PTR => {
                let (cv, _) = self.expr_t(callee)?;
                let p = self.sc(cv, TY_PTR)?;
                let mut vals = self.eval_args(argn)?;
                self.splat_args(ct, &mut vals, false)?;
                // `F: Fn*` with `F = fn(..)`: rustc's `FnPtrShim` (`lower_once_shim`).
                let raw = self.tb.ty[callee as usize];
                if self.cx.tkind(raw) != tk::FN_PTR
                    && let Some(&(def, ref a)) = self.tb.callee.get(&n)
                    && a.len() == 2
                    && matches!(self.cx.name_str(def), "call" | "call_mut" | "call_once")
                {
                    let (a0, a1) = (a[0], a[1]);
                    let args = vec![self.mono(a0)?, self.mono(a1)?];
                    if args[0] == ct {
                        let f = self.cx.func_id(self.b.m, Key::new(kind::ONCE, def, args));
                        let pl = self.obj(8, 8);
                        self.st(pl, TY_PTR, p);
                        let pp = self.addr_as(pl, crate::coro_live::EV_USE);
                        vals.insert(0, (V::Sc(pp, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, ct, 0)));
                        return self.with_call_dest(ret, rdst, |fx| fx.emit_call(Target::Direct(f), &vals, ret));
                    }
                }
                let lid = self.cx.ent(ct)[1];
                let sig_never = self.cx.list(lid).last().is_some_and(|&r| self.cx.tkind(r) == tk::NEVER);
                let call_ret = if sig_never { tyc::NEVER } else { ret };
                let v = if self.cx.is_c_abi_fn_ptr(ct) {
                    let cu = self.cx.fn_ptr_can_unwind(ct);
                    self.extern_call_target(CTarget::Indirect(p), None, &vals, call_ret, cu)?
                } else {
                    let dst = (!sig_never).then_some(rdst).flatten();
                    self.with_call_dest(call_ret, dst, |fx| fx.emit_call(Target::Indirect(p), &vals, call_ret))?
                };
                if sig_never && self.cx.tkind(ret) != tk::NEVER { self.undef(ret) } else { Ok(v) }
            }
            _ => self.call_callable(n, callee, argn, ret, rdst),
        }
    }

    /// Arms `sret_dst` and `sc_call_dst` for the current call around `emit`, clearing both on exit.
    fn with_call_dest(&mut self, ret: u32, rdst: Option<Pl>, emit: impl FnOnce(&mut Self) -> R<V>) -> R<V> {
        self.sret_dst = rdst.map(|d| (ret, d));
        self.sc_call_dst = self
            .cur_call
            .and_then(|cn| match self.sc_dest {
                Some((m, s, _)) if m == cn => {
                    self.sc_dest = None;
                    Some((ret, s))
                }
                _ => None,
            });
        let r = emit(self);
        self.sret_dst = None;
        self.sc_call_dst = None;
        r
    }

    /// `call_def` of the call being lowered, its result made at `rdst` (or scalar `sc_dest`) when one is given.
    fn final_call(&mut self, def: u32, args: Vec<u32>, vals: Vec<(V, u32)>, ret: u32, rdst: Option<Pl>) -> R<V> {
        self.with_call_dest(ret, rdst, |fx| fx.call_def(def, args, vals, ret))
    }

    /// A tuple struct or variant constructor called with its result's place `dst` given: each field is made in its
    /// place (`struct_expr`).
    fn ctor_into(&mut self, def: u32, t: u32, argn: &[u32], dst: Pl) -> R<V> {
        let vi = self.cx.variant_of_def(def);
        let tl = self.tl(t)?;
        let ftys = self.field_tys(t, vi)?;
        if ftys.len() != argn.len() {
            return Err(format!("constructor of {} fields called with {} arguments", ftys.len(), argn.len()));
        }
        let mark = self.arg_ents.len();
        for (i, &a) in argn.iter().enumerate() {
            let fp = self.field_pl_raw(dst, t, vi, i)?;
            let (v, _) = self.expr_dest(a, Some(fp))?;
            let ftl = self.tl(ftys[i])?;
            self.store_v(fp, v, &ftl);
            self.hold_part(fp, ftys[i], i + 1 == argn.len());
        }
        self.arg_ents.truncate(mark);
        self.set_variant(dst, t, vi)?;
        Ok(self.load_v(dst, &tl))
    }

    /// alloc's `write_box_via_move(b, x)` (`vec![..]`): the box first, then `x` made in it (rustc's MIR building writes
    /// the value straight into the box: a large `vec![[0; N]]` never is on the stack); returns the box.
    fn write_box_via_move(&mut self, argn: &[u32]) -> R<V> {
        let mark = self.arg_ents.len();
        let (bv, bt) = self.expr_t(argn[0])?;
        let btl = self.tl(bt)?;
        let bp = self.v_place(bv, &btl);
        // (Freed when `x` unwinds.)
        self.hold_part(bp, bt, false);
        let (dst, _) = self.box_deref(bp, bt)?;
        let (xv, xt) = self.expr_dest(argn[1], Some(dst))?;
        self.arg_ents.truncate(mark);
        let xtl = self.tl(xt)?;
        self.store_v(dst, xv, &xtl);
        Ok(self.load_v(bp, &btl))
    }

    fn maybe_splat(&mut self, def: u32, args: &[u32], vals: &mut Vec<(V, u32)>, method: bool) -> R<()> {
        let t = self.cx.w.ty_of.get(def as usize).copied().unwrap_or(0);
        if t == 0 || self.cx.tkind(t) != tk::FN_PTR {
            return Ok(());
        }
        let lid = self.cx.ent(t)[1];
        if concorde_ty::consts::fnh::splat(self.cx.tcx().list(lid)[0]).is_none() {
            return Ok(());
        }
        let sig = self.cx.mono(t, args)?;
        self.splat_args(sig, vals, method)
    }

    fn splat_args(&mut self, sig: u32, vals: &mut Vec<(V, u32)>, method: bool) -> R<()> {
        if sig == 0 || self.cx.tkind(sig) != tk::FN_PTR {
            return Ok(());
        }
        let lid = self.cx.ent(sig)[1];
        let Some(k) = concorde_ty::consts::fnh::splat(self.cx.tcx().list(lid)[0]) else { return Ok(()) };
        let l = self.cx.list(lid);
        let ins = &l[1..l.len() - 1];
        if (method && k == 0) || k >= ins.len() || vals.len() + 1 < ins.len() {
            return Ok(());
        }
        let n = vals.len() + 1 - ins.len();
        let tt = ins[k];
        let tl = self.tl(tt)?;
        let p = self.obj(tl.size, tl.align);
        let fts = self.field_tys(tt, 0)?;
        if fts.len() != n {
            return Err(format!("splatted tuple {} for {n} arguments", self.cx.show(tt)));
        }
        for (i, ((v, _), ft)) in vals.drain(k..k + n).zip(fts).enumerate() {
            let fp = self.field_pl(p, tt, 0, i)?;
            let ftl = self.tl(ft)?;
            self.store_v(fp, v, &ftl);
        }
        let tv = self.load_v(p, &tl);
        vals.insert(k, (tv, tt));
        Ok(())
    }

    /// Monomorphizes `self.tb.callee[n]` without cloning the raw `Vec<u32>` before mapping `self.mono`.
    pub(crate) fn mono_callee(&mut self, n: u32) -> R<Option<(u32, Vec<u32>)>> {
        let Some(&(def, ref raw)) = self.tb.callee.get(&n) else {
            return Ok(None);
        };
        let len = raw.len();
        if len == 0 {
            return Ok(Some((def, Vec::new())));
        }
        if len <= 8 {
            let mut buf = [0u32; 8];
            buf[..len].copy_from_slice(raw);
            let mut out = Vec::with_capacity(len);
            for &a in &buf[..len] {
                out.push(self.mono(a)?);
            }
            return Ok(Some((def, out)));
        }
        let raw = raw.clone();
        let mut out = Vec::with_capacity(len);
        for a in raw {
            out.push(self.mono(a)?);
        }
        Ok(Some((def, out)))
    }

    /// `f(args)` where `f` is a closure, a reference to one, or a `dyn Fn*` object.
    fn call_callable(&mut self, n: u32, callee: u32, argn: &[u32], ret: u32, rdst: Option<Pl>) -> R<V> {
        let (mut pl, mut t) = match self.callee_capture(callee)? {
            Some(x) => x,
            None => match self.adjusted(callee)? {
                crate::expr::St::P(p, t) => (p, t),
                other => self.into_place(other)?,
            },
        };
        // An owned box callee (`Box<dyn FnOnce()>`): a `call_once` moves its contents out.
        let owned_box = self.cx.box_inner(t).is_some().then_some(pl);
        let (pl0, t0) = (pl, t);
        let callee_info = self.mono_callee(n)?;
        // A reference whose own `Fn*` impl the checker named (`impl FnMut<(usize,)> for &mut Drain<'_, '_, T, F>`, the
        // callee of `generator(i)` in `try_from_fn_erased` once `F` is `&mut Drain`): the call goes to that impl, on
        // the reference itself (peeled, it would reach `Drain`, which has none: `[T; N]::map`).
        let own_ref_impl = match &callee_info {
            Some((def, a)) if !a.is_empty() && matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) => {
                a[0] == t
                    && self.cx.pointee(t).is_some_and(|p| self.cx.tkind(p) == tk::ADT)
                    && !matches!(self.cx.resolve_instance(*def, a), Instance::Unresolved(_, _))
            }
            _ => false,
        };
        // Peel references, boxes, and smart-pointer `Deref`s (the checker autoderefs the callee, e.g. `Arc<dyn Fn()>`).
        let mut deref_steps = 0u32;
        loop {
            if own_ref_impl {
                break;
            }
            if matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) {
                let pt = self.cx.pointee(t).unwrap();
                let tl = self.tl(t)?;
                let v = self.load_v(pl, &tl);
                let (d, m) = self.ptr_parts(v, t)?;
                pl = Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m };
                t = pt;
            } else if self.cx.box_inner(t).is_some() {
                (pl, t) = self.box_deref(pl, t)?;
            } else if self.cx.tkind(t) == tk::ADT && deref_steps < 16 {
                let has_own_fn = callee_info.as_ref().is_some_and(|(def, args)| {
                    let mut a = args.clone();
                    if let Some(a0) = a.first_mut() {
                        *a0 = t;
                    }
                    !matches!(self.cx.resolve_instance(*def, &a), Instance::Unresolved(_, _))
                });
                if has_own_fn {
                    break;
                }
                let (deref_mut, deref) = (self.cx.sess.lang.deref_mut, self.cx.sess.lang.deref);
                let want_mut = callee_info.as_ref().is_some_and(|(def, _)| self.cx.name_str(*def) == "call_mut");
                let can_deref = |fx: &mut Self, mutable: bool| {
                    let (tr, name) = if mutable { (deref_mut, "deref_mut") } else { (deref, "deref") };
                    fx.cx
                        .trait_fn(tr, name)
                        .ok()
                        .is_some_and(|df| !matches!(fx.cx.resolve_instance(df, &[t]), Instance::Unresolved(_, _)))
                };
                if can_deref(self, want_mut) {
                    (t, pl) = self.overloaded_deref(pl, t, want_mut)?;
                    deref_steps += 1;
                    continue;
                }
                if want_mut && can_deref(self, false) {
                    (t, pl) = self.overloaded_deref(pl, t, false)?;
                    deref_steps += 1;
                    continue;
                }
                break;
            } else {
                break;
            }
        }
        match self.cx.tkind(t) {
            // An `async` closure called through `Fn*` / `AsyncFnOnce`: its by-move future.
            tk::CLOSURE if self.is_by_move(ret) => {
                let by_value = match self.tb.callee.get(&n) {
                    Some(&(d, _)) => matches!(self.cx.name_str(d), "call_once" | "async_call_once"),
                    None => false,
                };
                let vals = self.eval_args(argn)?;
                if by_value && t == t0 {
                    let size = self.tl(t)?.size;
                    self.note_move_at(callee, pl0, size);
                }
                self.by_move_value(ret, pl, t, &vals)
            }
            tk::CLOSURE => {
                let e = self.cx.ent(t);
                let cargs = self.cx.list(e[2]);
                let key_args = cargs[..cargs.len() - 3].to_vec();
                // Preserve exact pre-arg `EV_BORROW` ordering in coroutines (where closure inlining is disabled).
                let coro_env = self.coro.is_some().then(|| self.addr(pl));
                let arg_vals = self.eval_args(argn)?;
                // A `FnOnce` closure's body owns its environment (a temporary callee too: `make()()`).
                if cargs[cargs.len() - 3] == concorde_ty::consts::ty::INT0 + 2 {
                    if t == t0 {
                        let size = self.tl(t)?.size;
                        self.note_move_at(callee, pl0, size);
                    } else {
                        self.note_move(callee);
                    }
                }
                // `emit_closure_call` always returns `Ok(Some(_))`, so return `R<V>` directly.
                self.with_call_dest(ret, rdst, |fx| fx.emit_closure_call(e[1], key_args, t, pl, coro_env, arg_vals, ret))
            }
            tk::FN_DEF => {
                let e = self.cx.ent(t);
                let args = self.cx.list(e[2]);
                let mut vals = self.eval_args(argn)?;
                self.maybe_splat(e[1], &args, &mut vals, false)?;
                self.with_call_dest(ret, rdst, |fx| fx.call_def(e[1], args, vals, ret))
            }
            tk::FN_PTR => {
                let p = self.ld(pl, TY_PTR);
                let mut vals = self.eval_args(argn)?;
                self.splat_args(t, &mut vals, false)?;
                if self.cx.is_c_abi_fn_ptr(t) {
                    let cu = self.cx.fn_ptr_can_unwind(t);
                    return self.extern_call_target(CTarget::Indirect(p), None, &vals, ret, cu);
                }
                self.with_call_dest(ret, rdst, |fx| fx.emit_call(Target::Indirect(p), &vals, ret))
            }
            tk::DYN => {
                let (def, mut args) = callee_info.ok_or("dyn call without a callee")?;
                // A call named on a box/ref of the object forwards directly to the object's method.
                if let Some(a0) = args.first_mut() {
                    *a0 = t;
                }
                let def = self.dyn_call_method(t, def)?;
                if let Some(bp) = owned_box && self.cx.name_str(def) == "call_once" {
                    self.note_box_contents_moved(callee, bp);
                }
                let (method, slot) = match self.cx.resolve_instance(def, &args) {
                    Instance::Virtual { method, slot } => {
                        self.cx.sh.mark_virt_called(method);
                        (method, slot)
                    }
                    other => {
                        let a: Vec<String> = args.iter().map(|&x| self.cx.show(x)).collect();
                        return Err(format!("dyn call of {} <{}> is not virtual: {other:?}", self.cx.path(def), a.join(", ")));
                    }
                };
                let data = self.addr(pl);
                let meta = pl.meta.ok_or("dyn place without a vtable")?;
                let mut vals = vec![(V::Sc(data, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, tyc::UNIT, 0))];
                vals.extend(self.eval_args(argn)?);
                if self.cx.track_caller(method) {
                    let loc = self.caller_arg()?;
                    vals.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
                }
                let fp = self.vtable_fn(meta, slot);
                let before = self.b.m.n_ops;
                let v = self.with_call_dest(ret, rdst, |fx| fx.emit_call(Target::Indirect(fp), &vals, ret))?;
                self.record_virt_call_site(before, fp, method, &args);
                Ok(v)
            }
            // A type with its own `Fn*` impls: `extern "rust-call"` method with arguments packed as one tuple.
            tk::ADT | tk::REF | tk::REF_MUT if own_ref_impl || self.cx.tkind(t) == tk::ADT => {
                let (def, mut args) = callee_info.ok_or("call of a struct without a callee")?;
                if let Some(a0) = args.first_mut() {
                    *a0 = t;
                }
                let tup_t = *args.get(1).ok_or("Fn* call without an argument tuple")?;
                let recv = match self.cx.name_str(def) {
                    "call_once" => {
                        let tl = self.tl(t)?;
                        self.note_move(callee);
                        (self.load_v(pl, &tl), t)
                    }
                    name => {
                        let rt = self.cx.tcx().mk(if name == "call_mut" { tk::REF_MUT } else { tk::REF }, t, 0);
                        (V::Sc(self.addr(pl), TY_PTR), rt)
                    }
                };
                let ttl = self.tl(tup_t)?;
                let tp = self.obj(ttl.size, ttl.align);
                for (i, &a) in argn.iter().enumerate() {
                    let (v, at) = self.expr_t(a)?;
                    let fp = self.field_pl(tp, tup_t, 0, i)?;
                    let atl = self.tl(at)?;
                    self.store_v(fp, v, &atl);
                }
                let tv = self.load_v(tp, &ttl);
                self.with_call_dest(ret, rdst, |fx| fx.call_def(def, args, vec![recv, (tv, tup_t)], ret))
            }
            _ => Err(format!("call of a value of type {}", self.cx.show(t))),
        }
    }

    pub(crate) fn emit_closure_call(
        &mut self,
        def: u32,
        key_args: Vec<u32>,
        clo_ty: u32,
        pl: Pl,
        coro_env: Option<Slot>,
        mut arg_vals: Vec<(V, u32)>,
        ret: u32,
    ) -> R<V> {
        if let Some(v) = self.try_inline_closure(def, &key_args, clo_ty, pl, &arg_vals, ret)? {
            return Ok(v);
        }
        let f = self.cx.func_id(self.b.m, Key::new(kind::CLOSURE, def, key_args));
        let env = coro_env.unwrap_or_else(|| self.addr(pl));
        arg_vals.insert(0, (V::Sc(env, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, clo_ty, 0)));
        self.emit_call(Target::Direct(f), &arg_vals, ret)
    }

    /// In a closure, a callee `f: &mut ... &mut F` of the enclosing fn that the closure captured only behind
    /// references (`capture_expr::call` peels all `REF`/`REF_MUT` layers, so the capture is `*..*f`): the place of
    /// the captured `F` (or an intermediate reference layer if captured shallower).
    fn callee_capture(&mut self, callee: u32) -> R<Option<(Pl, u32)>> {
        if self.clo.is_none() {
            return Ok(None);
        }
        let Some((var, chain)) = self.chain_of_named(callee) else { return Ok(None) };
        let root = self.binding_root(var);
        if self.locals.contains_key(&root) || self.capture_place(root, &chain)?.is_some() {
            return Ok(None);
        }
        let mut projs = chain;
        let mut t = self.nty(callee)?;
        while matches!(self.cx.tkind(t), tk::REF | tk::REF_MUT) {
            projs.push(concorde_check::capture_place::PK::Deref);
            if let Some(c) = self.capture_place(root, &projs)? {
                return Ok(Some(c));
            }
            t = self.cx.pointee(t).unwrap();
        }
        Ok(None)
    }

    /// The method a call of the object `t` (`dyn Fn*`) goes through: its own trait's (`call` of `dyn Fn`, `call_mut`
    /// of `dyn FnMut`), as rustc's overloaded call picks it by autoderef, whatever trait the checker named for the
    /// callee (`F: FnOnce` with `F = &dyn Fn()` in `catch_unwind::do_call` names `FnOnce::call_once`, whose vtable
    /// slot holds a by-value shim).
    fn dyn_call_method(&mut self, t: u32, def: u32) -> R<u32> {
        use concorde_ty::solve_cpu::consts::lk;
        let lid = self.cx.ent(t)[1];
        let l = self.cx.list(lid);
        let principal = concorde_ty::solve_cpu::tcx::dyn_parts(&l).principal;
        match self.cx.w.lk(principal) {
            lk::FN => self.cx.trait_fn(principal, "call"),
            lk::FN_MUT => self.cx.trait_fn(principal, "call_mut"),
            _ => Ok(def),
        }
    }

    /// The data pointer and vtable of the receiver of a virtual call: a reference or raw pointer to the object, or a
    /// smart pointer to it (`self: Box<Self>`, `Rc<Self>`, `Pin<&mut Self>`: rustc's `DispatchFromDyn` receivers), whose
    /// one non-zero-sized field leads, field by field, to the pointer. The vtable's fn takes the data pointer in its
    /// place (`Box<T>` and the like of a sized `T` are that pointer).
    fn dyn_receiver(&mut self, v: V, t: u32) -> R<(Slot, Slot)> {
        if self.cx.pointee(t).is_some() {
            let (d, m) = self.ptr_parts(v, t)?;
            return Ok((d, m.ok_or("virtual call on a thin pointer")?));
        }
        // The object by value (`self` of a method of `dyn Tr`, `unsized_fn_params`): its place; the slot is a vtable
        // shim that moves the value out of it (`kind::VSHIM`).
        if let V::Mem(p) = v
            && let Some(m) = p.meta
            && self.cx.tkind(t) == tk::DYN
        {
            return Ok((self.addr(p), m));
        }
        let tl = self.tl(t)?;
        let mut p = match v {
            V::Mem(p) => p,
            other => {
                let p = self.obj(tl.size, tl.align);
                self.store_v(p, other, &tl);
                p
            }
        };
        let mut ty = t;
        for _ in 0..16 {
            if self.cx.is_fat(ty) {
                return Ok(self.load_fat(p));
            }
            if self.cx.tkind(ty) != tk::ADT {
                break;
            }
            let tys = self.field_tys(ty, 0)?;
            let mut next = None;
            for (i, &ft) in tys.iter().enumerate() {
                if self.tl(ft)?.size != 0 {
                    next = Some((i, ft));
                    break;
                }
            }
            let Some((i, ft)) = next else { break };
            p = self.field_pl(p, ty, 0, i)?;
            ty = ft;
        }
        Err(format!("virtual call on a receiver of type {} without a vtable", self.cx.show(t)))
    }

    /// `simd_shuffle_const_generic::<T, U, I>(a, b)`: `simd_shuffle(a, b, I)` with the indices of the const argument
    /// `I` (a `&'static [u32]`, kept unevaluated by `eval_consts`).
    fn shuffle_const_generic(&mut self, c: u32, vals: &[(V, u32)], ret: u32) -> R<V> {
        use concorde_ty::consts::{CONST_TAG, ty};
        let tcx = self.cx.tcx();
        let st = tcx.mk(tk::SLICE, ty::UINT0 + 2, 0);
        let it = tcx.mk(tk::REF, st, 0);
        if c & CONST_TAG == 0 {
            return Err("simd_shuffle_const_generic without its indices".into());
        }
        let cv = self.cx.kept_const(c & !CONST_TAG, it)?;
        let (Some((0, target, add)), Some(n)) = (cv.ptrs.first(), cv.bytes.get(8..16)) else {
            return Err("simd_shuffle_const_generic: indices that are not a slice".into());
        };
        let n = u64::from_le_bytes(n.try_into().unwrap()) as usize;
        let bytes = match target {
            crate::ceval::CTarget::Mem(m) | crate::ceval::CTarget::Own(m) => m.bytes.clone(),
            crate::ceval::CTarget::Ro(b) => b.to_vec(),
            _ => return Err("simd_shuffle_const_generic: indices in a static".into()),
        };
        let idx = bytes.get(*add as usize..*add as usize + 4 * n).ok_or("simd_shuffle_const_generic: short indices")?;
        let len = self.cx.tcx().intern_list(&[concorde_ty::consts::ck::VALUE, ty::UINT0 + 5, n as u32, 0]);
        let at = self.cx.tcx().mk(tk::ARRAY, ty::UINT0 + 2, len);
        let p = self.obj(4 * n as u32, 4);
        for (i, w) in idx.chunks(4).enumerate() {
            let k = self.konst(TY_I32, u32::from_le_bytes(w.try_into().unwrap()) as u64);
            self.st(p.at(4 * i as u32), TY_I32, k);
        }
        let v = vec![vals[0], vals[1], (V::Mem(p), at)];
        self.simd_intrinsic("simd_shuffle", &v, ret)?.ok_or_else(|| "simd_shuffle of these types".into())
    }

    /// The function pointer in slot `slot` of the vtable at `vt`.
    pub fn vtable_fn(&mut self, vt: Slot, slot: u32) -> Slot {
        let d = self.tmp(TY_PTR);
        self.b.load(TY_PTR, d, vt, slot * 8);
        d
    }

    /// Calls the fn `def` with the (monomorphic) full generic arguments `args`.
    pub fn call_def(&mut self, def: u32, args: Vec<u32>, vals: Vec<(V, u32)>, ret: u32) -> R<V> {
        let w = self.cx.w;
        if matches!(w.kind(def), dk::STRUCT | dk::VARIANT) {
            return self.build_ctor(def, ret, &vals);
        }
        // A program's own declaration of an intrinsic with its indices as a const parameter
        // (`#[rustc_intrinsic] unsafe fn simd_shuffle_const_generic<T, U, const I: &'static [u32]>(a: T, b: T) -> U`).
        if self.cx.name_str(def) == "simd_shuffle_const_generic"
            && self.cx.item_attr(def, "rustc_intrinsic")
            && let [_, _, c] = args[..]
        {
            return self.shuffle_const_generic(c, &vals, ret);
        }
        if self.cx.is_foreign(def) {
            if self.cx.name_str(def) == "panic_impl" {
                return self.panic_impl_call(&vals, ret);
            }
            if let Some(v) = self.allocator_shim(def, &vals, ret)? {
                return Ok(v);
            }
            if let Some(v) = self.panic_runtime(def, &vals, ret)? {
                return Ok(v);
            }
            if let Some(v) = self.llvm_intrinsic(def)? {
                return Ok(v);
            }
            if let Some(f) = self.cx.exported_fn(def) {
                return self.call_def(f, args, vals, ret);
            }
            if let Some(f) = self.cx.compiler_builtin_fn(def) {
                return self.call_def(f, args, vals, ret);
            }
            return self.extern_call(def, &vals, ret);
        }
        let path = self.cx.path_str(def);
        // A `#[rustc_intrinsic]` fn the program or one of its libraries declares (`#![feature(intrinsics)]`) is the
        // intrinsic of its name.
        let own_name = (self.cx.in_user_crates(def) && self.cx.has_attr(def, "rustc_intrinsic"))
            .then(|| path.rsplit("::").next().unwrap_or("").to_string());
        // (Methods of the traits in `core::intrinsics`, `bounds::FloatPrimitive::to_bits`, are not intrinsics.)
        if let Some(name) = path
            .strip_prefix("core::intrinsics::")
            .or_else(|| path.strip_prefix("alloc::intrinsics::"))
            .or(own_name.as_deref())
            && !matches!(w.kind(w.parent(def)), dk::TRAIT | dk::IMPL)
        {
            // An intrinsic without bespoke lowering that has a fallback body (`fabs`: `from_bits(to_bits() & !SIGN)`) is
            // that body, called like any fn.
            match self.intrinsic(name, &args, vals.clone(), ret) {
                Err(e) if e.ends_with("is not supported yet") && self.cx.body_of(def).is_ok() => {}
                r => return r,
            }
        }
        // `ptr::drop_in_place`'s helper (lang item `drop_glue`): its body is empty, the compiler puts the type's drop
        // glue in its place.
        if path == "core::ptr::drop_glue" {
            let (v, t) = *vals.first().ok_or("drop_glue without an argument")?;
            let pt = self.cx.pointee(t).ok_or("drop_glue of a non-reference")?;
            let (d, m) = self.ptr_parts(v, t)?;
            self.drop_value(Pl { b: crate::fx::Base::Ptr(d), off: 0, meta: m }, pt)?;
            return Ok(V::Zst);
        }
        // A C-variadic fn of the program (`unsafe extern "C" fn f(x: i32, args: ...)`): the variadic arguments go
        // where its `VaList` reads them, after the named ones' stack words; it takes the named ones.
        let mut vals = vals;
        if let Some(n) = self.variadic_fixed(def)
            && vals.len() > n
        {
            let tys: Vec<u32> = vals[..n].iter().map(|v| v.1).collect();
            let stk = self.named_stack_bytes(&tys, ret)?;
            self.variadic_args(&vals[n..], stk)?;
            vals.truncate(n);
        }
        let mut args = args;
        // `FromResidual<R = <Self as Try>::Residual>::from_residual(residual: R)` carries `{unsupported:default-params}`
        // when called through `R: Try` (`ControlFlow::from_try`); recover the concrete residual type from `vals[0]`.
        if path == "core::ops::try_trait::FromResidual::from_residual"
            && args.len() >= 2
            && self.cx.tkind(args[1]) == tk::ERROR
            && let Some(&(_, r_ty)) = vals.first()
        {
            args[1] = r_ty;
        }
        let inst = self.cx.resolve_instance(def, &args);
        match inst {
            // `Fn*::call*` of a closure named as a method (`zero.call_mut(())`, `FnOnce::call_once(c, args)`): the
            // solver answers with the closure's body (a stand-in def past the world's); the arguments tuple untupled,
            // as for the `closure_once` shim.
            Instance::Item { def: d, .. } if self.cx.sess.closure(d).is_some() => {
                self.shim_call(def, &args, "closure_once", vals, ret)
            }
            Instance::Item { def: d, args: a } => {
                // Defense-in-depth: a `-> !` callee takes no `sret` even if a caller coerced its node type directly.
                let sig_never = self.sig_returns_never(d, &a);
                let call_ret = if sig_never { tyc::NEVER } else { ret };
                if let Some(v) = self.special_item(d, &a, &vals, ret)? {
                    return Ok(v);
                }
                if !sig_never
                    && let Some(v) = self.try_inline_leaf(d, &a, &vals, ret)?
                {
                    return Ok(v);
                }
                let mut vals = vals;
                if self.cx.track_caller(d) {
                    let loc = self.caller_arg()?;
                    vals.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
                }
                let f = self.cx.func_id(self.b.m, Key::item(d, a));
                let v = if self.cx.is_c_abi_def(d) {
                    if self.become_call.is_some() && self.become_call == self.cur_call {
                        self.become_call = None;
                    }
                    let cu = self.unwinds && !self.cx.cannot_unwind(d);
                    self.extern_call_target(CTarget::Direct(f), None, &vals, call_ret, cu)?
                } else {
                    let (mask, cap) = self.cx.direct_item_fast_arg(d);
                    self.callee_nounwind = self.unwinds && self.cx.cannot_unwind(d);
                    self.emit_call_with_mask(Target::Direct(f), &vals, call_ret, mask, cap)?
                };
                if sig_never && self.cx.tkind(ret) != tk::NEVER { self.undef(ret) } else { Ok(v) }
            }
            Instance::Virtual { method, slot } => {
                self.cx.sh.mark_virt_called(method);
                let sig_never = self.sig_returns_never(method, &args);
                let call_ret = if sig_never { tyc::NEVER } else { ret };
                let (recv, rt) = *vals.first().ok_or("virtual call without a receiver")?;
                let (d, vt) = self.dyn_receiver(recv, rt)?;
                let fp = self.vtable_fn(vt, slot);
                // `extern "rust-call"` vtable slots take unpacked `(data_ptr, arg0, arg1, ...)` while explicit
                // `Fn*::call*` calls (including blanket forwarding impls like `impl FnMut for &mut F` when
                // `F = dyn FnMut`) pass a packed argument tuple in `vals[1]`.
                let mut v2 = if self.cx.abi_name(method) == Some("rust-call") && vals.len() == 2 {
                    let (tv, tt) = vals[1];
                    let ttl = self.tl(tt)?;
                    let tp = self.v_place(tv, &ttl);
                    let mut unpacked = vec![(V::Sc(d, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, tyc::UNIT, 0))];
                    for (i, ft) in self.field_tys(tt, 0)?.into_iter().enumerate() {
                        let fp = self.field_pl(tp, tt, 0, i)?;
                        let ftl = self.tl(ft)?;
                        unpacked.push((self.load_v(fp, &ftl), ft));
                    }
                    unpacked
                } else {
                    let mut v2 = vals.clone();
                    v2[0] = (V::Sc(d, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, tyc::UNIT, 0));
                    v2
                };
                if self.cx.track_caller(def) {
                    let loc = self.caller_arg()?;
                    v2.push((V::Sc(loc, TY_PTR), self.cx.loc_ref_ty()?));
                }
                let before = self.b.m.n_ops;
                let v = self.emit_call(Target::Indirect(fp), &v2, call_ret)?;
                self.record_virt_call_site(before, fp, method, &args);
                if sig_never && self.cx.tkind(ret) != tk::NEVER { self.undef(ret) } else { Ok(v) }
            }
            Instance::Shim { args: a, builtin, method } => self.shim_call(method, &a, builtin, vals, ret),
            Instance::Unresolved(st, why) => {
                let a: Vec<String> = args.iter().map(|&x| self.cx.show(x)).collect();
                Err(format!("cannot resolve {} <{}> ({st:?}, {why:?})", self.cx.path(def), a.join(", ")))
            }
        }
    }

    /// Records an `OP_CALLIND` / `OP_TAILCALLIND` site calling vtable function pointer slot `fp` for trait method
    /// `method` + instantiation `args` so closed-world single-impl vtable devirtualization can rewrite it to a direct
    /// `OP_CALL` / `OP_TAILCALL`.
    #[inline]
    fn record_virt_call_site(&mut self, before: usize, fp: Slot, method: u32, args: &[u32]) {
        if !self.cx.opt_policy().vfe || self.cx.ceval.mode {
            return;
        }
        let ops = &self.b.m.ops.as_slice()[before..self.b.m.n_ops];
        if let Some(rel) = ops.iter().rposition(|o| matches!(o.code, OP_CALLIND | OP_TAILCALLIND) && o.a == fp) {
            let sig_hash = self.cx.dyn_method_sig_hash(method, args);
            self.b.m.virt_call_sites.push(((before + rel) as u32, method, sig_hash));
        }
    }

    fn shim_call(&mut self, method: u32, args: &[u32], builtin: &str, vals: Vec<(V, u32)>, ret: u32) -> R<V> {
        let name = self.cx.name_of(method);
        match builtin {
            "clone" if name == "clone" => {
                let (d, _) = self.ptr_parts(vals[0].0, vals[0].1)?;
                let tl = self.tl(ret)?;
                let (p, dst) = (Pl::ptr(d), self.obj(tl.size, tl.align));
                let fields = match self.cx.tkind(ret) {
                    tk::TUPLE => {
                        let l = self.cx.ent(ret)[1];
                        self.cx.list(l)
                    }
                    tk::CLOSURE if self.cx.tcx().coro_of(ret).is_none() => self.cx.coro_upvars(ret),
                    _ => vec![],
                };
                if fields.is_empty() || self.cx.is_copy(ret) {
                    self.copy(dst, p, tl.size);
                } else {
                    for (i, &ft) in fields.iter().enumerate() {
                        let (sp, dp) = (self.field_pl(p, ret, 0, i)?, self.field_pl(dst, ret, 0, i)?);
                        let a = self.addr(sp);
                        let rty = self.cx.tcx().mk(tk::REF, ft, 0);
                        let cv = self.call_def(method, vec![ft], vec![(V::Sc(a, TY_PTR), rty)], ft)?;
                        let ftl = self.tl(ft)?;
                        self.store_v(dp, cv, &ftl);
                    }
                }
                Ok(self.load_v(dst, &tl))
            }
            "clone" if name == "clone_from" => {
                let st = args[0];
                let tl = self.tl(st)?;
                if tl.size == 0 {
                    return Ok(V::Zst);
                }
                let (dd, _) = self.ptr_parts(vals[0].0, vals[0].1)?;
                let (sd, _) = self.ptr_parts(vals[1].0, vals[1].1)?;
                let (dst, src) = (Pl::ptr(dd), Pl::ptr(sd));
                if self.cx.is_copy(st) {
                    self.copy(dst, src, tl.size);
                } else {
                    let clone_m = self.cx.trait_fn(self.cx.w.parent(method), "clone")?;
                    let cv = self.call_def(clone_m, vec![st], vec![vals[1]], st)?;
                    let old = self.obj(tl.size, tl.align);
                    self.copy(old, dst, tl.size);
                    self.store_v(dst, cv, &tl);
                    if self.cx.needs_drop(st) {
                        self.drop_value(old, st)?;
                    }
                }
                Ok(V::Zst)
            }
            "fn_ptr_addr" if name == "addr" => Ok(V::Sc(self.sc(vals[0].0, TY_PTR)?, TY_PTR)),
            "fn_ptr" | "closure_once" if vals.len() == 2 => {
                let ((sv, sty), (tv, tt)) = (vals[0], vals[1]);
                let st = args[0];
                let ttl = self.tl(tt)?;
                let tp = self.v_place(tv, &ttl);
                let mut avals = vec![];
                for (i, ft) in self.field_tys(tt, 0)?.into_iter().enumerate() {
                    let fp = self.field_pl(tp, tt, 0, i)?;
                    let ftl = self.tl(ft)?;
                    avals.push((self.load_v(fp, &ftl), ft));
                }
                let by_ref = sty != st;
                let spl = if by_ref {
                    Pl::ptr(self.ptr_parts(sv, sty)?.0)
                } else {
                    let stl = self.tl(st)?;
                    self.v_place(sv, &stl)
                };
                let e = self.cx.ent(st);
                match self.cx.tkind(st) {
                    tk::FN_PTR => {
                        let f = self.cx.func_id(self.b.m, Key::new(kind::ONCE, method, args.to_vec()));
                        let p = self.addr(spl);
                        avals.insert(0, (V::Sc(p, TY_PTR), self.cx.tcx().mk(tk::PTR_MUT, st, 0)));
                        self.emit_call(Target::Direct(f), &avals, ret)
                    }
                    tk::FN_DEF => {
                        let a = self.cx.list(e[2]);
                        self.call_def(e[1], a, avals, ret)
                    }
                    tk::CLOSURE if self.is_by_move(ret) => self.by_move_value(ret, spl, st, &avals),
                    tk::CLOSURE => {
                        let cl = self.cx.list(e[2]);
                        let key_args = cl[..cl.len() - 3].to_vec();
                        let v = self.emit_closure_call(e[1], key_args, st, spl, None, avals, ret)?;
                        if !by_ref && cl[cl.len() - 3] != tyc::INT0 + 2 {
                            self.drop_value(spl, st)?;
                        }
                        Ok(v)
                    }
                    _ => Err(format!("shim {builtin} for {}", self.cx.show(st))),
                }
            }
            "coroutine" => {
                let key = self.cx.coro_key(args[0], kind::CORO_SHIM);
                let f = self.cx.func_id(self.b.m, key);
                self.emit_call(Target::Direct(f), &vals, ret)
            }
            _ => Err(format!("shim {builtin} for {} ({} args)", self.cx.path(method), args.len())),
        }
    }

    /// Builds a tuple struct / variant value from constructor arguments (directly into `dst` when provided).
    pub fn build_ctor_into(&mut self, def: u32, t: u32, vals: &[(V, u32)], dst: Option<Pl>) -> R<V> {
        let vi = self.cx.variant_of_def(def);
        let tl = self.tl(t)?;
        let p = dst.unwrap_or_else(|| self.obj(tl.size, tl.align));
        for (i, &(v, ft)) in vals.iter().enumerate() {
            let fp = self.field_pl_raw(p, t, vi, i)?;
            let ftl = self.tl(ft)?;
            self.store_v(fp, v, &ftl);
        }
        self.set_variant(p, t, vi)?;
        Ok(self.load_v(p, &tl))
    }

    /// Builds a tuple struct / variant value from constructor arguments.
    pub fn build_ctor(&mut self, def: u32, t: u32, vals: &[(V, u32)]) -> R<V> {
        let dst = match self.sret_dst {
            Some((dt, d)) if dt == t => {
                self.sret_dst = None;
                Some(d)
            }
            _ => None,
        };
        self.build_ctor_into(def, t, vals, dst)
    }

    /// The allocator shim rustc generates. `__rust_alloc` and friends call the `#[global_allocator]` static's
    /// `GlobalAlloc` methods (with a `Layout` made from the size and alignment), or std's `__rdl_*` without one.
    /// `__rust_alloc_error_handler` is the `#[alloc_error_handler]`, std's `rust_oom` (it prints "memory allocation of N
    /// bytes failed" and aborts), or alloc's default handler without std; `__rust_no_alloc_shim_is_unstable_v2` does
    /// nothing.
    fn allocator_shim(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let name = self.cx.name_of(def);
        let (rdl, method) = match name.as_str() {
            "__rust_no_alloc_shim_is_unstable_v2" => return Ok(Some(V::Zst)),
            "__rust_alloc" => ("std::alloc::__default_lib_allocator::__rdl_alloc", "alloc"),
            "__rust_dealloc" => ("std::alloc::__default_lib_allocator::__rdl_dealloc", "dealloc"),
            "__rust_realloc" => ("std::alloc::__default_lib_allocator::__rdl_realloc", "realloc"),
            "__rust_alloc_zeroed" => ("std::alloc::__default_lib_allocator::__rdl_alloc_zeroed", "alloc_zeroed"),
            "__rust_alloc_error_handler" => {
                // std's handler when std is linked (its bodies are checked), else alloc's default.
                if let Some(oom) = self.cx.f.def("std::alloc::rust_oom").filter(|&d| self.cx.body_of(d).is_ok()) {
                    let layout = self.layout_value(vals[0].0, vals[1].0)?;
                    return self.call_def(oom, vec![], vec![layout], ret).map(Some);
                }
                ("alloc::alloc::__alloc_error_handler::__rdl_alloc_error_handler", "")
            }
            _ => return Ok(None),
        };
        if !method.is_empty()
            && let Some(ga) = self.cx.global_allocator()
        {
            let t = self.cx.static_ty(ga)?;
            let ga_tr = self.cx.f.def("core::alloc::global::GlobalAlloc").ok_or("no GlobalAlloc trait")?;
            let f = self.cx.trait_fn(ga_tr, method)?;
            let (sp, _) = self.static_place(ga)?;
            let sref = self.addr(sp);
            let rt = self.cx.tcx().mk(tk::REF, t, 0);
            let mut args = vec![(V::Sc(sref, TY_PTR), rt)];
            match method {
                "dealloc" => {
                    args.push(vals[0]);
                    args.push(self.layout_value(vals[1].0, vals[2].0)?);
                }
                "realloc" => {
                    args.push(vals[0]);
                    args.push(self.layout_value(vals[1].0, vals[2].0)?);
                    args.push(vals[3]);
                }
                _ => args.push(self.layout_value(vals[0].0, vals[1].0)?),
            }
            return self.call_def(f, vec![t], args, ret).map(Some);
        }
        let Some(d) = self.cx.f.def(rdl) else {
            return Err(format!(
                "allocator shim: `{rdl}` not found (a program without std needs a `#[global_allocator]`)"
            ));
        };
        let f = self.cx.func_id(self.b.m, Key::item(d, vec![]));
        if self.cx.is_c_abi_def(d) {
            return self.extern_call_target(CTarget::Direct(f), None, vals, ret, false).map(Some);
        }
        let (mask, cap) = self.cx.direct_item_fast_arg(d);
        self.emit_call_with_mask(Target::Direct(f), vals, ret, mask, cap).map(Some)
    }

    /// Direct nounwind call to `std::alloc::__default_lib_allocator::{__rdl_alloc, __rdl_alloc_zeroed}(size, align) -> *mut u8`
    /// matching `allocator_shim` ABI so `alloc_opt` (`I-07` MT-TLS slab & `I-08a/b` heap-to-stack promotion) sees the
    /// allocation directly in the caller!
    pub(crate) fn emit_rdl_alloc_direct(&mut self, rdl_def: u32, byte_len: Slot, align_k: Slot) -> R<Slot> {
        let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
        let ptr_u8_ty = self.cx.tcx().mk(tk::PTR_MUT, concorde_ty::consts::ty::UINT0, 0);
        let vals = [(V::Sc(byte_len, TY_I64), usize_ty), (V::Sc(align_k, TY_I64), usize_ty)];
        let f = self.cx.func_id(self.b.m, Key::item(rdl_def, vec![]));
        let v = if self.cx.is_c_abi_def(rdl_def) {
            self.extern_call_target(CTarget::Direct(f), None, &vals, ptr_u8_ty, false)?
        } else {
            let (mask, cap) = self.cx.direct_item_fast_arg(rdl_def);
            self.callee_nounwind = self.unwinds;
            self.emit_call_with_mask(Target::Direct(f), &vals, ptr_u8_ty, mask, cap)?
        };
        self.sc(v, TY_PTR)
    }

    /// Direct diverging call to `std::alloc::rust_oom(Layout::from_size_align_unchecked(size, align)) -> !`.
    pub(crate) fn emit_rust_oom_direct(&mut self, oom_def: u32, byte_len: Slot, align_k: Slot) -> R<()> {
        let layout = self.layout_value(V::Sc(byte_len, TY_I64), V::Sc(align_k, TY_I64))?;
        let _ = self.call_def(oom_def, vec![], vec![layout], concorde_ty::consts::ty::NEVER)?;
        Ok(())
    }

    /// The panic runtime's entry points. A program that unwinds calls the definitions in `panic_unwind` and std
    /// (`internal_symbol`). Otherwise (`LOWER.md`, "Unwinding") nothing unwinds, so starting a panic (after the
    /// hook printed its message) ends the process the way an uncaught panic in `main` does under unwinding: std's
    /// cleanup (stdout is flushed), then exit status 101. `__rust_panic_cleanup` (catching a panic) is unreachable.
    fn panic_runtime(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        let name = self.cx.name_of(def);
        if let Some(d) = self.internal_symbol(&name) {
            return self.call_def(d, vec![], vals.to_vec(), ret).map(Some);
        }
        match name.as_str() {
            "__rust_start_panic" => {
                let exit = self.cx.f.def("std::process::exit").ok_or("no std::process::exit")?;
                let code = self.konst(TY_I32, 101);
                let i32_ty = concorde_ty::consts::ty::INT0 + 2;
                self.call_def(exit, vec![], vec![(V::Sc(code, TY_I32), i32_ty)], concorde_ty::consts::ty::NEVER)?;
                self.undef(ret).map(Some)
            }
            "__rust_panic_cleanup" => {
                self.b.trap();
                self.b.block();
                self.undef(ret).map(Some)
            }
            _ => Ok(None),
        }
    }

    /// LLVM intrinsics that `core_arch` declares in `extern "unadjusted"` blocks: the barriers. `isb` (the hint of
    /// `core::hint::spin_loop`) orders nothing a program can observe and is a no-op; `dmb` and `dsb` are full fences.
    /// Any other is unsupported, so the calling function becomes a stub here: as an import it would name a symbol
    /// libSystem lacks (the Rust name of an LLVM intrinsic), which the driver looked up only to stub the caller then
    /// (1,610 functions of std hello, 2,309 imports, 8-13 ms of lookups).
    fn llvm_intrinsic(&mut self, def: u32) -> R<Option<V>> {
        if !self.cx.is_llvm_intrinsic(def) {
            return Ok(None);
        }
        let link = self.cx.link_name(def).unwrap_or_default();
        match link.as_str() {
            "llvm.aarch64.isb" | "llvm.x86.sse2.pause" | "llvm.x86.sse2.clflush" => return Ok(Some(V::Zst)),
            "llvm.aarch64.dmb"
            | "llvm.aarch64.dsb"
            | "llvm.x86.sse2.lfence"
            | "llvm.x86.sse2.mfence"
            | "llvm.x86.sse.sfence" => {
                self.b.fence(ORD_ACQREL);
                return Ok(Some(V::Zst));
            }
            _ => {}
        }
        match self.cx.name_str(def) {
            "isb" | "pause" | "clflush" => Ok(Some(V::Zst)),
            "dmb" | "dsb" | "lfence" | "mfence" | "sfence" => {
                self.b.fence(ORD_ACQREL);
                Ok(Some(V::Zst))
            }
            name => Err(format!(
                "LLVM intrinsic `{name}` (`{link}`, extern \"unadjusted\") called other than directly"
            )),
        }
    }

    /// `Layout::from_size_align_unchecked(size, align)` (the alignment as a `usize` or an `Alignment`).
    fn layout_value(&mut self, size: V, align: V) -> R<(V, u32)> {
        let usize_ty = concorde_ty::consts::ty::UINT0 + 5;
        let ctor = (0..16)
            .find_map(|i| self.cx.f.def(&format!("core::alloc::layout::{{impl#{i}}}::from_size_align_unchecked")))
            .ok_or("no Layout::from_size_align_unchecked")?;
        let ld = self.cx.f.def("core::alloc::layout::Layout").ok_or("no Layout")?;
        let lt = self.cx.tcx().adt(ld, &[]);
        let v = self.call_def(ctor, vec![], vec![(size, usize_ty), (align, usize_ty)], lt)?;
        Ok((v, lt))
    }

    /// Whether callee `def` instantiated with `args` has a signature returning `!`.
    fn sig_returns_never(&mut self, def: u32, args: &[u32]) -> bool {
        let Some(&sig) = self.cx.w.ty_of.get(def as usize) else { return false };
        if sig == 0 || self.cx.tkind(sig) != tk::FN_PTR {
            return false;
        }
        let lid = self.cx.ent(sig)[1];
        let l = self.cx.list(lid);
        let Some(&raw_ret) = l.last() else { return false };
        if raw_ret == tyc::NEVER {
            return true;
        }
        if args.is_empty() {
            return false;
        }
        self.cx.mono(raw_ret, args).is_ok_and(|r| self.cx.tkind(r) == tk::NEVER)
    }

    /// A C call through the GOT (AAPCS64 for scalars and pointers).
    /// The number of fixed parameters of a C-variadic foreign fn, `None` for others.
    fn variadic_fixed(&mut self, def: u32) -> Option<usize> {
        let t = self.cx.w.ty_of[def as usize];
        if t == 0 || self.cx.tkind(t) != tk::FN_PTR {
            return None;
        }
        let e = self.cx.ent(t);
        let l = self.cx.list(e[1]);
        (l[0] & concorde_ty::consts::fnh::VARIADIC != 0).then(|| l.len() - 2)
    }

    /// Whether scalar type `t` (peeling `#[repr(transparent)]` single non-ZST newtypes) is a signed integer.
    pub(crate) fn is_signed_int_ty(&mut self, mut t: u32) -> bool {
        for _ in 0..8 {
            match self.cx.tkind(t) {
                tk::INT => return true,
                tk::ADT => {
                    let concorde_layout::tycx::Kind::Adt(a) = self.cx.kind_of(t) else { return false };
                    if !a.repr.transparent || a.variants.len() != 1 {
                        return false;
                    }
                    let Ok(fts) = self.field_tys(t, 0) else { return false };
                    let Some(inner) = fts.into_iter().find(|&ft| self.tl(ft).is_ok_and(|tl| tl.size != 0)) else {
                        return false;
                    };
                    t = inner;
                }
                _ => return false,
            }
        }
        false
    }

    /// C default argument promotions for variadic calls (`f32 -> f64`, narrow ints -> `i32`).
    fn promote_c_vararg(&mut self, ty: u8, t: u32, s: Slot) -> (u8, Slot) {
        match ty {
            TY_F32 => {
                let d = self.tmp(TY_F64);
                self.b.op(OP_FPEXT, TY_F64, 0, d, s, 0);
                (TY_F64, d)
            }
            TY_I8 | TY_I16 => {
                let signed = self.is_signed_int_ty(t);
                (TY_I32, self.int_conv(s, ty, TY_I32, signed))
            }
            _ => (ty, s),
        }
    }

    fn alloc_c_ret_mem(&mut self, rtl: &crate::ty::TL, need_mem: bool) -> Option<(Pl, Slot)> {
        need_mem.then(|| {
            let m = self.obj(rtl.size.max(16).next_multiple_of(8), rtl.align.max(8));
            (m, self.addr_as(m, crate::coro_live::EV_DEF))
        })
    }

    fn emit_c_call_tail(&mut self, target: CTarget, al: u32, ret: u32, can_unwind: bool) -> bool {
        let pad = if can_unwind { self.unwind_pad() } else { 0 };
        match target {
            CTarget::Import(imp) => self.b.op(OP_CALLEXT, TY_I64, 0, al, imp.0, pad),
            CTarget::Direct(fid) => self.b.op(OP_CALL, TY_I64, 0, 0, fid.0, pad),
            CTarget::Indirect(ptr) => self.b.op(OP_CALLIND, TY_I64, 0, al, ptr, pad),
        }
        if self.cx.tkind(ret) == tk::NEVER {
            self.b.trap();
            self.b.block();
            return true;
        }
        false
    }

    fn read_c_scalar_ret(&mut self, rtl: &crate::ty::TL) -> V {
        let Some(ty) = rtl.sc else { return V::Zst };
        let d = self.tmp(ty);
        self.b.op(if matches!(ty, TY_F32 | TY_F64) { OP_RETVALF } else { OP_RETVAL }, ty, 0, d, 0, 0);
        V::Sc(d, ty)
    }

    /// The variadic arguments of a C-variadic call, on the stack from byte `stk` of the outgoing area, 8 bytes per
    /// argument (16, aligned, for `I128`) after C's default promotions (`f32` to `f64`, narrow integers to `int`): how
    /// Apple arm64 passes them, and where a C-variadic definition's `VaList` reads them (`va_list_param`).
    fn variadic_args(&mut self, vals: &[(V, u32)], mut stk: u32) -> R<()> {
        let out_args = crate::fx::effective_out_args(self.cx);
        for &(v, t) in vals {
            let ty = self.tl(t)?.sc.ok_or("C-variadic argument of an aggregate type")?;
            let s = self.sc(v, ty)?;
            let (ty, s) = self.promote_c_vararg(ty, t, s);
            if ty == TY_I128 {
                stk = (stk + 15) & !15;
            }
            let size = if ty == TY_I128 { 16 } else { 8 };
            if stk + size > out_args {
                let need = stk + size;
                if need <= crate::fx::MAX_OUT_ARGS {
                    panic!("call needs {need} B of outgoing stack arguments, {out_args} reserved");
                }
                return Err("C-variadic call with more stack arguments than reserved".into());
            }
            self.b.op(OP_ARGSTK, ty, 0, 0, s, stk);
            stk += size;
        }
        Ok(())
    }

    /// Bytes of the outgoing stack area the named arguments of types `tys` take in the internal convention (after an
    /// sret pointer for `ret`): where a C-variadic call's variadic part starts.
    pub fn named_stack_bytes(&mut self, tys: &[u32], ret: u32) -> R<u32> {
        let is_x86 = self.cx.target.arch == concorde_load::Arch::X86_64;
        let fast_arg = self.cx.fast_reg_arg();
        let mut irtys = vec![];
        let mut next_gpr = 0u32;
        if self.ret_abi_of_ty(ret)? == RetAbi::Ind {
            irtys.push(TY_PTR);
            next_gpr = 1;
        }
        for &t in tys {
            let sz = self.tl(t)?.size;
            match ArgAbi::next_for_size(sz, fast_arg, is_x86, &mut next_gpr) {
                ArgAbi::Zst => {}
                ArgAbi::W8 => irtys.push(TY_I64),
                ArgAbi::W16 => irtys.push(TY_I128),
                ArgAbi::W24 => irtys.extend_from_slice(&[TY_I64; 3]),
                ArgAbi::W32 => irtys.extend_from_slice(&[TY_I64; 4]),
                ArgAbi::W40 => irtys.extend_from_slice(&[TY_I64; 5]),
                ArgAbi::W48 => irtys.extend_from_slice(&[TY_I64; 6]),
                ArgAbi::Ind => irtys.push(TY_PTR),
            }
        }
        Ok(crate::abi::arg_places_for(is_x86, &irtys).1)
    }

    pub fn extern_call(&mut self, def: u32, vals: &[(V, u32)], ret: u32) -> R<V> {
        let raw = self.cx.link_name(def).unwrap_or_else(|| self.cx.name_of(def));
        let imp = self.import_c(&raw);
        let fixed = self.variadic_fixed(def);
        let can_unwind = matches!(self.cx.abi_name(def), Some("C-unwind" | "system-unwind"));
        self.extern_call_target(CTarget::Import(imp), fixed, vals, ret, can_unwind)
    }

    pub fn extern_call_target(
        &mut self,
        target: CTarget,
        fixed: Option<usize>,
        vals: &[(V, u32)],
        ret: u32,
        can_unwind: bool,
    ) -> R<V> {
        if self.cx.target.arch == concorde_load::Arch::X86_64 {
            return self.extern_call_sysv(target, fixed, vals, ret, can_unwind);
        }
        use crate::cabi::CClass;
        let is_darwin = self.cx.target.is_darwin();
        let mut moves: Vec<(u8, u8, u32, Slot, u32)> = vec![];
        let (mut ni, mut nf, mut stk) = (0u32, 0u32, 0u32);
        let align_stk = |stk: u32, align: u32| (stk + align - 1) & !(align - 1);
        let push_stk = |moves: &mut Vec<(u8, u8, u32, Slot, u32)>, stk: &mut u32, ty: u8, s: Slot, sz: u32, packed: u32| {
            *stk = align_stk(*stk, sz);
            moves.push((OP_ARGSTK, ty, *stk, s, packed));
            *stk += sz;
        };
        let stk_packed = u32::from(is_darwin);
        let push_gpr = |moves: &mut Vec<(u8, u8, u32, Slot, u32)>, ni: &mut u32, stk: &mut u32, ty: u8, s: Slot| {
            if *ni < 8 {
                moves.push((OP_ARG, ty, *ni, s, 0));
                *ni += 1;
            } else {
                push_stk(moves, stk, ty, s, 8, stk_packed);
            }
        };
        for (i, &(v, t)) in vals.iter().enumerate() {
            let is_vararg = fixed.is_some_and(|n| i >= n);
            if is_darwin && is_vararg {
                continue;
            }
            let tl = self.tl(t)?;
            let Some(ty) = tl.sc else {
                match self.c_class(t)? {
                    CClass::Ignore => {}
                    CClass::Words(n) => {
                        let p = self.c_copy(v, t)?;
                        if !is_darwin && tl.align >= 16 {
                            ni = (ni + 1) & !1;
                        }
                        if ni + n > 8 {
                            ni = 8;
                            if !is_darwin && tl.align >= 16 {
                                stk = align_stk(stk, 16);
                            }
                        }
                        for k in 0..n {
                            let w = self.tmp(TY_I64);
                            self.b.load(TY_I64, w, p, 8 * k);
                            push_gpr(&mut moves, &mut ni, &mut stk, TY_I64, w);
                        }
                    }
                    CClass::Hfa(fty, n) => {
                        let (p, w) = (self.c_copy(v, t)?, if fty == TY_F32 { 4 } else { 8 });
                        if nf + n <= 8 {
                            for k in 0..n {
                                moves.push((OP_VLD, fty, nf, p, w * k));
                                nf += 1;
                            }
                        } else {
                            nf = 8;
                            if !is_darwin {
                                stk = align_stk(stk, 8);
                            }
                            for k in 0..n {
                                let f = self.tmp(fty);
                                self.b.load(fty, f, p, w * k);
                                push_stk(&mut moves, &mut stk, fty, f, w, 1);
                            }
                            if !is_darwin {
                                stk = align_stk(stk, 8);
                            }
                        }
                    }
                    CClass::Indirect => {
                        let p = self.c_copy(v, t)?;
                        push_gpr(&mut moves, &mut ni, &mut stk, TY_PTR, p);
                    }
                }
                continue;
            };
            let s = self.sc(v, ty)?;
            let (ty, s) = if is_vararg { self.promote_c_vararg(ty, t, s) } else { (ty, s) };
            match ty {
                TY_F32 | TY_F64 => {
                    if nf < 8 {
                        moves.push((OP_ARGF, ty, nf, s, 0));
                        nf += 1;
                    } else if is_darwin {
                        push_stk(&mut moves, &mut stk, ty, s, if ty == TY_F32 { 4 } else { 8 }, 1);
                    } else {
                        push_stk(&mut moves, &mut stk, ty, s, 8, 0);
                    }
                }
                TY_I8 | TY_I16 | TY_I32 => {
                    if ni < 8 {
                        let signed = ty != TY_I32 && self.is_signed_int_ty(t);
                        moves.push((if signed { OP_ARGS } else { OP_ARG }, ty, ni, s, 0));
                        ni += 1;
                    } else if is_darwin {
                        let (sz, packed) = if self.is_darwin_c_composite(t) { (8, 0) } else { (tsize(ty), 1) };
                        push_stk(&mut moves, &mut stk, ty, s, sz, packed);
                    } else {
                        push_stk(&mut moves, &mut stk, ty, s, 8, 0);
                    }
                }
                TY_I128 => {
                    if !is_darwin {
                        ni = (ni + 1) & !1;
                    }
                    if ni + 2 <= 8 {
                        moves.push((OP_ARG, ty, ni, s, 0));
                        ni += 2;
                    } else {
                        ni = 8;
                        push_stk(&mut moves, &mut stk, ty, s, 16, stk_packed);
                    }
                }
                _ => push_gpr(&mut moves, &mut ni, &mut stk, ty, s),
            }
        }
        let out_args = crate::fx::effective_out_args(self.cx);
        if stk > out_args {
            if stk <= crate::fx::MAX_OUT_ARGS {
                panic!("call needs {stk} B of outgoing stack arguments, {out_args} reserved");
            }
            return Err("C call with more stack arguments than reserved".into());
        }
        if is_darwin && let Some(n) = fixed {
            self.variadic_args(&vals[n.min(vals.len())..], align_stk(stk, 8))?;
        }
        let rtl = self.tl(ret)?;
        let rclass = if rtl.sc.is_none() && self.cx.tkind(ret) != tk::NEVER { Some(self.c_class(ret)?) } else { None };
        let rmem = self.alloc_c_ret_mem(&rtl, !matches!(rclass, Some(CClass::Ignore) | None));
        if let (Some(CClass::Indirect), Some((_, p))) = (rclass, rmem) {
            moves.push((OP_ARGS, TY_PTR, 0, p, 0));
        }
        for (op, ty, at, s, off) in moves {
            match op {
                OP_ARGSTK => self.b.op(OP_ARGSTK, ty, off as u16, 0, s, at),
                OP_VLD => self.b.vld(ty, at as u8, s, off),
                _ => self.b.op(op, ty, at as u16, 0, s, 0),
            }
        }
        if self.emit_c_call_tail(target, 0, ret, can_unwind) {
            return Ok(V::Zst);
        }
        if let (Some(class), Some((mem, p))) = (rclass, rmem) {
            match class {
                CClass::Words(n) => {
                    let ty = if n == 1 { TY_I64 } else { TY_I128 };
                    let d = self.tmp(ty);
                    self.b.op(OP_RETVAL, ty, 0, d, 0, 0);
                    self.b.store(ty, p, d, 0);
                }
                CClass::Hfa(fty, n) => {
                    let w = if fty == TY_F32 { 4 } else { 8 };
                    for k in 0..n {
                        self.b.vst(fty, k as u8, p, w * k);
                    }
                }
                CClass::Indirect | CClass::Ignore => {}
            }
            return self.c_result(mem, ret);
        }
        Ok(self.read_c_scalar_ret(&rtl))
    }

    /// System V AMD64 C call (`x86_64-apple-darwin` & `x86_64-unknown-linux-{gnu,musl}`):
    /// 6 GPR arg regs (`0..=5`: `rdi, rsi, rdx, rcx, r8, r9`), 8 FP arg regs (`0..=7`: `xmm0..xmm7`),
    /// hidden `sret` pointer in `rdi` shifting remaining GPRs to `1..=5`, eightbyte aggregate classification,
    /// `i128`/2-word spill without consuming `r9` when `ni == 5`, and variadic vector count `nf` in `OP_CALLEXT.d` (`al`).
    fn extern_call_sysv(
        &mut self,
        target: CTarget,
        fixed: Option<usize>,
        vals: &[(V, u32)],
        ret: u32,
        can_unwind: bool,
    ) -> R<V> {
        use crate::cabi::{SysVClass, SysVEb};
        let rtl = self.tl(ret)?;
        let rclass = if rtl.sc.is_none() && self.cx.tkind(ret) != tk::NEVER { Some(self.sysv_class(ret)?) } else { None };
        let rmem = self.alloc_c_ret_mem(&rtl, !matches!(rclass, Some(SysVClass::Ignore) | None));
        let mut moves: Vec<(u8, u8, u32, Slot)> = vec![];
        let (mut ni, mut nf, mut stk) = (0u32, 0u32, 0u32);
        let align_stk = |stk: u32, align: u32| (stk + align - 1) & !(align - 1);
        let push_stk = |moves: &mut Vec<(u8, u8, u32, Slot)>, stk: &mut u32, ty: u8, s: Slot, sz: u32| {
            let a = sz.max(8);
            *stk = align_stk(*stk, a);
            moves.push((OP_ARGSTK, ty, *stk, s));
            *stk += a;
        };
        if let (Some(SysVClass::Memory), Some((_, p))) = (rclass, rmem) {
            moves.push((OP_ARG, TY_PTR, 0, p));
            ni = 1;
        }
        for (i, &(v, t)) in vals.iter().enumerate() {
            let is_vararg = fixed.is_some_and(|n| i >= n);
            let tl = self.tl(t)?;
            let Some(ty) = tl.sc else {
                match self.sysv_class(t)? {
                    SysVClass::Ignore => {}
                    SysVClass::Memory => {
                        let p = self.c_copy(v, t)?;
                        if tl.align >= 16 {
                            stk = align_stk(stk, 16);
                        }
                        for k in 0..tl.size.div_ceil(8) {
                            let w = self.tmp(TY_I64);
                            self.b.load(TY_I64, w, p, 8 * k);
                            push_stk(&mut moves, &mut stk, TY_I64, w, 8);
                        }
                    }
                    SysVClass::Regs(ebs, n) => {
                        let p = self.c_copy(v, t)?;
                        let slice = &ebs[..n as usize];
                        let need_gp = slice.iter().filter(|&&e| matches!(e, SysVEb::Int)).count() as u32;
                        let need_fp = slice.iter().filter(|&&e| matches!(e, SysVEb::Sse(_))).count() as u32;
                        if ni + need_gp <= 6 && nf + need_fp <= 8 {
                            for (k, &eb) in slice.iter().enumerate() {
                                let (op, ety, reg) = match eb {
                                    SysVEb::Int => { let r = ni; ni += 1; (OP_ARG, TY_I64, r) }
                                    SysVEb::Sse(fty) => { let r = nf; nf += 1; (OP_ARGF, fty, r) }
                                };
                                let w = self.tmp(ety);
                                self.b.load(ety, w, p, 8 * k as u32);
                                moves.push((op, ety, reg, w));
                            }
                        } else {
                            if tl.align >= 16 {
                                stk = align_stk(stk, 16);
                            }
                            for k in 0..n as u32 {
                                let w = self.tmp(TY_I64);
                                self.b.load(TY_I64, w, p, 8 * k);
                                push_stk(&mut moves, &mut stk, TY_I64, w, 8);
                            }
                        }
                    }
                }
                continue;
            };
            let s = self.sc(v, ty)?;
            let (ty, s) = if is_vararg { self.promote_c_vararg(ty, t, s) } else { (ty, s) };
            match ty {
                TY_F32 | TY_F64 => {
                    if nf < 8 {
                        moves.push((OP_ARGF, ty, nf, s));
                        nf += 1;
                    } else {
                        push_stk(&mut moves, &mut stk, ty, s, 8);
                    }
                }
                TY_I128 => {
                    // System V AMD64: if `ni == 5`, spill both words together to stack without consuming `r9`.
                    if ni + 2 <= 6 {
                        moves.push((OP_ARG, TY_I128, ni, s));
                        ni += 2;
                    } else {
                        push_stk(&mut moves, &mut stk, TY_I128, s, 16);
                    }
                }
                _ => {
                    if ni < 6 {
                        let signed = matches!(ty, TY_I8 | TY_I16) && self.is_signed_int_ty(t);
                        moves.push((if signed { OP_ARGS } else { OP_ARG }, ty, ni, s));
                        ni += 1;
                    } else {
                        push_stk(&mut moves, &mut stk, ty, s, 8);
                    }
                }
            }
        }
        let out_args = crate::fx::effective_out_args(self.cx);
        if stk > out_args {
            if stk <= crate::fx::MAX_OUT_ARGS {
                panic!("call needs {stk} B of outgoing stack arguments, {out_args} reserved");
            }
            return Err("C call with more stack arguments than reserved".into());
        }
        for (op, ty, at, s) in moves {
            if op == OP_ARGSTK {
                self.b.op(OP_ARGSTK, ty, 0, 0, s, at);
            } else {
                self.b.op(op, ty, at as u16, 0, s, 0);
            }
        }
        if self.emit_c_call_tail(target, if fixed.is_some() { nf } else { 0 }, ret, can_unwind) {
            return Ok(V::Zst);
        }
        if let (Some(class), Some((mem, p))) = (rclass, rmem) {
            if let SysVClass::Regs(ebs, n) = class {
                let (mut ri, mut rf) = (0u16, 0u16);
                for (k, &eb) in ebs[..n as usize].iter().enumerate() {
                    let (op, ety, reg) = match eb {
                        SysVEb::Int => { let r = ri; ri += 1; (OP_RETVAL, TY_I64, r) }
                        SysVEb::Sse(fty) => { let r = rf; rf += 1; (OP_RETVALF, fty, r) }
                    };
                    let d = self.tmp(ety);
                    self.b.op(op, ety, reg, d, 0, 0);
                    self.b.store(ety, p, d, 8 * k as u32);
                }
            }
            return self.c_result(mem, ret);
        }
        Ok(self.read_c_scalar_ret(&rtl))
    }

    /// The address of the function a fn item type names (for reification and `as` casts).
    pub fn fn_item_ptr(&mut self, t: u32) -> R<Slot> {
        if self.cx.tkind(t) != tk::FN_DEF {
            return Err("reify of a non-fn-item".into());
        }
        let e = self.cx.ent(t);
        let (def, args) = (e[1], self.cx.list(e[2]));
        let key = if matches!(self.cx.w.kind(def), dk::STRUCT | dk::VARIANT) {
            Key::new(kind::CTOR, def, args)
        } else {
            match self.cx.resolve_instance(def, &args) {
                Instance::Item { def, args } if self.cx.track_caller(def) => Key::new(kind::TRACK, def, args),
                Instance::Item { def, args } if self.cx.fast_arg_mask(def) != 0 => Key::new(kind::ABI_SHIM, def, args),
                Instance::Item { def, args } => Key::item(def, args),
                Instance::Virtual { method, .. } => {
                    self.cx.sh.mark_virt_called(method);
                    Key::new(kind::VIRT, def, args)
                }
                Instance::Shim { args, builtin: "coroutine", .. } => self.cx.coro_key(args[0], kind::CORO_SHIM),
                other => return Err(format!("fn pointer to {other:?}")),
            }
        };
        let f = self.cx.func_id(self.b.m, key);
        let d = self.tmp(TY_PTR);
        self.b.func_addr(d, f);
        Ok(d)
    }
}
