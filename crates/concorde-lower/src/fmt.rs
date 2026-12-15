//! `format_args!` (`E_FORMAT_ARGS`, concorde-expand `FORMAT.md`) to a `core::fmt::Arguments` value in rustc 1.99's
//! encoding (`core/src/fmt/mod.rs`): a literal-only template is a `&'static str` with `args = len << 1 | 1`; otherwise
//! a byte template (length-prefixed pieces, placeholders `0xC0 | fields`, a final 0) and an array of `rt::Argument`s,
//! one per placeholder in order (a borrow of the argument plus its trait's `fmt`), then the `usize` counts that
//! dynamic widths and precisions read.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_check::ast::k;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_expand::builtins::format::{Count, FmtTrait, Piece, Placeholder};
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::Instance;

const WIDTH_FLAG: u32 = 1 << 27;
const PRECISION_FLAG: u32 = 1 << 28;
const ALIGN_UNKNOWN: u32 = 3 << 29;
const FAST_FMT_MAX_PIECES: usize = 24;
const FAST_FMT_MAX_INTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastArgKind {
    /// `&...&str` (`n_derefs >= 1` ref layers to `tk::STR`, or `0` for an unsized `str` place).
    Str { n_derefs: u8 },
    /// `&...&alloc::string::String` (`n_derefs` ref layers).
    String { n_derefs: u8 },
    /// `&...&bool`.
    Bool { n_derefs: u8 },
    /// `&...&char`.
    Char { n_derefs: u8 },
    /// `&...&int` (`ir_ty in TY_I8..=TY_I64`, excluding `TY_I128` and `char`).
    Int { ir_ty: u8, signed: bool, n_derefs: u8 },
}

#[inline]
fn is_plain_spec(p: &Placeholder) -> bool {
    p.fill == ' ' && p.align == 0 && p.flags == 0 && p.width == Count::None && p.precision == Count::None
}

#[inline]
fn placeholder_fast_ok(p: &Placeholder, kind: FastArgKind) -> bool {
    if !is_plain_spec(p) {
        return false;
    }
    match kind {
        FastArgKind::Int { .. } => matches!(p.trait_, FmtTrait::Display | FmtTrait::LowerHex | FmtTrait::UpperHex),
        FastArgKind::Str { .. } | FastArgKind::String { .. } | FastArgKind::Bool { .. } | FastArgKind::Char { .. } => {
            p.trait_ == FmtTrait::Display
        }
    }
}

fn trait_path(t: FmtTrait) -> &'static str {
    match t {
        FmtTrait::Display => "core::fmt::Display",
        FmtTrait::Debug => "core::fmt::Debug",
        FmtTrait::LowerExp => "core::fmt::LowerExp",
        FmtTrait::UpperExp => "core::fmt::UpperExp",
        FmtTrait::Octal => "core::fmt::Octal",
        FmtTrait::Pointer => "core::fmt::Pointer",
        FmtTrait::Binary => "core::fmt::Binary",
        FmtTrait::LowerHex => "core::fmt::LowerHex",
        FmtTrait::UpperHex => "core::fmt::UpperHex",
    }
}

/// A literal piece: one length byte for up to 127 bytes, else `0x80` and a 16-bit length (split at char boundaries).
fn push_lit(out: &mut Vec<u8>, s: &str) {
    let mut rest = s;
    while !rest.is_empty() {
        if rest.len() < 0x80 {
            out.push(rest.len() as u8);
            out.extend_from_slice(rest.as_bytes());
            return;
        }
        let mut n = rest.len().min(u16::MAX as usize);
        while !rest.is_char_boundary(n) {
            n -= 1;
        }
        out.push(0x80);
        out.extend_from_slice(&(n as u16).to_le_bytes());
        out.extend_from_slice(&rest.as_bytes()[..n]);
        rest = &rest[n..];
    }
}

/// The placeholder's bytes; `count_entry(arg)` is the index of the `usize` entry for a dynamic width or precision.
fn push_placeholder(out: &mut Vec<u8>, p: &Placeholder, count_entry: &dyn Fn(u32) -> u16) {
    let align = match p.align {
        1 => 0,
        2 => 2 << 29,
        3 => 1 << 29,
        _ => ALIGN_UNKNOWN,
    };
    let mut flags = p.fill as u32 | (p.flags & 0x3f) << 21 | align;
    if p.width != Count::None {
        flags |= WIDTH_FLAG;
    }
    if p.precision != Count::None {
        flags |= PRECISION_FLAG;
    }
    let mut b0 = 0xC0u8;
    let mut fields = vec![];
    if flags != ' ' as u32 | ALIGN_UNKNOWN {
        b0 |= 1;
        fields.extend_from_slice(&flags.to_le_bytes());
    }
    for (count, present, indirect) in [(&p.width, 2u8, 16u8), (&p.precision, 4, 32)] {
        match *count {
            Count::None => {}
            Count::Lit(v) => {
                b0 |= present;
                fields.extend_from_slice(&(v as u16).to_le_bytes());
            }
            Count::Arg(a) => {
                b0 |= present | indirect;
                fields.extend_from_slice(&count_entry(a).to_le_bytes());
            }
        }
    }
    out.push(b0);
    out.extend_from_slice(&fields);
}

impl Fx<'_, '_, '_> {
    pub fn format_args(&mut self, n: u32) -> R<V> {
        let rec_i = self.tb.body.payload[n as usize] as usize;
        let rec = self.cx.prov.ex.formats.get(rec_i).cloned().ok_or("format_args record missing")?;
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let out = self.obj(tl.size, tl.align);
        let (f_tpl, f_args) = (self.field_pl(out, t, 0, 0)?, self.field_pl(out, t, 0, 1)?);
        let phs: Vec<&Placeholder> =
            rec.pieces.iter().filter_map(|p| if let Piece::Arg(a) = p { Some(a) } else { None }).collect();
        if phs.is_empty() {
            let s: String = rec.pieces.iter().map(|p| if let Piece::Lit(l) = p { l.as_str() } else { "" }).collect();
            let off = self.cx.rodata(self.b.m, s.as_bytes());
            let p = self.tmp(TY_PTR);
            self.b.global_addr(p, true, off);
            self.st(f_tpl, TY_PTR, p);
            let a = self.konst(TY_I64, (s.len() as u64) << 1 | 1);
            self.st(f_args, TY_I64, a);
            return Ok(self.load_v(out, &tl));
        }
        // The arguments, borrowed in order (temporaries live to the end of the statement).
        let kids = self.kids(n);
        let mut argp: Vec<(Slot, u32)> = vec![];
        for &c in &kids {
            let (pl, at) = self.place_adj(c)?;
            argp.push((self.addr(pl), at));
        }
        let mut counts: Vec<u32> = vec![];
        for p in &phs {
            for c in [&p.width, &p.precision] {
                if let Count::Arg(a) = *c
                    && !counts.contains(&a)
                {
                    counts.push(a);
                }
            }
        }
        let n_ph = phs.len();
        let mut tpl = vec![];
        for piece in &rec.pieces {
            match piece {
                Piece::Lit(s) => push_lit(&mut tpl, s),
                Piece::Arg(p) => {
                    push_placeholder(&mut tpl, p, &|a| (n_ph + counts.iter().position(|&x| x == a).unwrap_or(0)) as u16)
                }
            }
        }
        tpl.push(0);
        // `rt::Argument { ty: ArgumentType::Placeholder { value, formatter, .. } | ArgumentType::Count(u16) }`.
        let arg_def = self.cx.f.def("core::fmt::rt::Argument").ok_or("no core::fmt::rt::Argument")?;
        let arg_t = self.cx.tcx().adt(arg_def, &[]);
        let atl = self.tl(arg_t)?;
        let ty_t = self.field_tys(arg_t, 0)?[0];
        let m = n_ph + counts.len();
        let arr = self.obj(atl.size * m as u32, atl.align);
        let arr_p = self.addr(arr);
        for (i, p) in phs.iter().enumerate() {
            let (vp, vt) = *argp.get(p.arg as usize).ok_or("format argument index out of range")?;
            let f = self.fmt_fn(p.trait_, vt)?;
            let e = Pl { b: Base::Ptr(arr_p), off: atl.size * i as u32, meta: None };
            let tp = self.field_pl(e, arg_t, 0, 0)?;
            self.set_variant(tp, ty_t, 0)?;
            let (fv, ff) = (self.field_pl(tp, ty_t, 0, 0)?, self.field_pl(tp, ty_t, 0, 1)?);
            self.st(fv, TY_PTR, vp);
            self.st(ff, TY_PTR, f);
        }
        for (k, &a) in counts.iter().enumerate() {
            let (vp, _) = *argp.get(a as usize).ok_or("format count index out of range")?;
            let v = self.tmp(TY_I16);
            self.b.load(TY_I16, v, vp, 0);
            let e = Pl { b: Base::Ptr(arr_p), off: atl.size * (n_ph + k) as u32, meta: None };
            let tp = self.field_pl(e, arg_t, 0, 0)?;
            self.set_variant(tp, ty_t, 1)?;
            let fc = self.field_pl(tp, ty_t, 1, 0)?;
            self.st(fc, TY_I16, v);
        }
        let off = self.cx.rodata(self.b.m, &tpl);
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, true, off);
        self.st(f_tpl, TY_PTR, p);
        self.st(f_args, TY_PTR, arr_p);
        Ok(self.load_v(out, &tl))
    }

    /// The address of `<T as Trait>::fmt` for a format trait.
    fn fmt_fn(&mut self, tr: FmtTrait, t: u32) -> R<Slot> {
        let path = trait_path(tr);
        let td = self.cx.f.def(path).ok_or_else(|| format!("no {path}"))?;
        let fns = self.cx.w.trait_fns.get(&td).cloned().unwrap_or_default();
        let m = fns.into_iter().find(|&d| self.cx.name_str(d) == "fmt").ok_or_else(|| format!("no {path}::fmt"))?;
        let key = match self.cx.resolve_instance(m, &[t]) {
            Instance::Item { def, args } => Key::item(def, args),
            other => return Err(format!("{path}::fmt for {}: {other:?}", self.cx.show(t))),
        };
        let f = self.cx.func_id(self.b.m, key);
        let d = self.tmp(TY_PTR);
        self.b.func_addr(d, f);
        Ok(d)
    }

    /// Classifies an argument expression's adjusted monomorphic type for closed-world fast `String` formatting.
    fn classify_fast_fmt_arg(&mut self, mut ty: u32, string_ty: u32) -> Option<FastArgKind> {
        let mut n_derefs = 0u8;
        while matches!(self.cx.tkind(ty), tk::REF | tk::REF_MUT) {
            let pt = self.cx.pointee(ty)?;
            n_derefs = n_derefs.checked_add(1)?;
            ty = pt;
        }
        let kd = self.cx.tkind(ty);
        if kd == tk::STR {
            return Some(FastArgKind::Str { n_derefs });
        }
        if ty == string_ty {
            return Some(FastArgKind::String { n_derefs });
        }
        if kd == tk::BOOL {
            return Some(FastArgKind::Bool { n_derefs });
        }
        if kd == tk::CHAR {
            return Some(FastArgKind::Char { n_derefs });
        }
        if let Some((ir_ty, signed)) = self.cx.tint(ty)
            && matches!(ir_ty, TY_I8 | TY_I16 | TY_I32 | TY_I64)
        {
            return Some(FastArgKind::Int { ir_ty, signed, n_derefs });
        }
        None
    }

    /// Peels `k` thin pointer/reference indirections starting from place `pl`, returning the place of the target.
    fn peel_thin_refs(&mut self, pl: Pl, k: u8) -> Pl {
        if k == 0 {
            return pl;
        }
        let mut p = self.ld(pl, TY_PTR);
        for _ in 1..k {
            let next = self.tmp(TY_PTR);
            self.b.load(TY_PTR, next, p, 0);
            p = next;
        }
        Pl { b: Base::Ptr(p), off: 0, meta: None }
    }

    /// Peels `E_PAREN` without adjustments to check if `node` is an `E_FORMAT_ARGS` expression.
    fn unwrap_format_args(&self, mut node: u32) -> Option<u32> {
        loop {
            if self.tb.adj.get(&node).is_some_and(|a| !a.is_empty()) {
                return None;
            }
            match self.nk(node) {
                k::E_PAREN => node = self.kids(node)[0],
                k::E_FORMAT_ARGS => return Some(node),
                _ => return None,
            }
        }
    }

    /// Closed-world direct lowering for `write!(s, ...)` / `writeln!(s, ...)` on `alloc::string::String` and
    /// `format!(...)` (`alloc::fmt::format`) when every placeholder uses default `Display` (or plain `{:x}`/`{:X}` on
    /// primitives) over `&str`, `String`, `bool`, `char`, or `u8..=u64/usize/i8..=i64/isize`: bypasses
    /// `core::fmt::Arguments` template parsing & dynamic formatter vtables completely.
    pub fn try_fast_string_fmt(
        &mut self,
        def: u32,
        args: &[u32],
        argn: &[u32],
        ret: u32,
        call_site: Option<u32>,
        rdst: Option<Pl>,
    ) -> R<Option<V>> {
        if self.cx.ceval.mode
            || self.coro.is_some()
            || self.promote
            || self.cx.small_reserve > 0
            || (self.become_call.is_some() && self.become_call == self.cur_call)
        {
            return Ok(None);
        }
        let name = self.cx.name_str(def);
        let is_format_fn = name == "format" && argn.len() == 1;
        let is_write_fmt = name == "write_fmt" && argn.len() == 2;
        if !is_write_fmt && !is_format_fn {
            return Ok(None);
        }
        let fmt_node = match self.unwrap_format_args(if is_write_fmt { argn[1] } else { argn[0] }) {
            Some(n) => n,
            None => return Ok(None),
        };
        let Some(write_tr) = self.cx.f.def("core::fmt::Write") else {
            return Ok(None);
        };
        let Some(string_def) = self.cx.f.def("alloc::string::String") else {
            return Ok(None);
        };
        let string_ty = self.cx.tcx().adt(string_def, &[]);
        let ref_mut_string_ty = self.cx.tcx().mk(tk::REF_MUT, string_ty, 0);
        let write_str_tr = self.cx.trait_fn(write_tr, "write_str")?;
        let write_char_tr = self.cx.trait_fn(write_tr, "write_char")?;

        let (n_buf_derefs, fmt_result_ty) = if is_write_fmt {
            let write_fmt_tr = self.cx.trait_fn(write_tr, "write_fmt")?;
            let is_str_impl = if def == write_fmt_tr {
                args.first().copied().is_some_and(|a0| a0 == string_ty || a0 == ref_mut_string_ty)
            } else {
                matches!(self.cx.resolve_instance(write_fmt_tr, &[string_ty]), Instance::Item { def: d, .. } if d == def)
                    || matches!(
                        self.cx.resolve_instance(write_fmt_tr, &[ref_mut_string_ty]),
                        Instance::Item { def: d, .. } if d == def
                    )
            };
            if !is_str_impl {
                return Ok(None);
            }
            let rt = self.ety(argn[0])?;
            let derefs = if rt == ref_mut_string_ty {
                0u8
            } else if self.cx.tkind(rt) == tk::REF_MUT && self.cx.pointee(rt) == Some(ref_mut_string_ty) {
                1u8
            } else {
                return Ok(None);
            };
            (derefs, ret)
        } else {
            let Some(fmt_fn_def) = self.cx.f.def("alloc::fmt::format") else {
                return Ok(None);
            };
            if def != fmt_fn_def || ret != string_ty {
                return Ok(None);
            }
            let Some(res_def) = self.cx.f.def("core::result::Result") else {
                return Ok(None);
            };
            let Some(err_def) = self.cx.f.def("core::fmt::Error") else {
                return Ok(None);
            };
            let unit_ty = self.cx.tcx().tuple(&[]);
            let err_ty = self.cx.tcx().adt(err_def, &[]);
            (0u8, self.cx.tcx().adt(res_def, &[unit_ty, err_ty]))
        };

        let rec_i = self.tb.body.payload[fmt_node as usize] as usize;
        let Some(rec) = self.cx.prov.ex.formats.get(rec_i).cloned() else {
            return Ok(None);
        };
        if rec.pieces.len() > FAST_FMT_MAX_PIECES {
            return Ok(None);
        }
        let kids = self.kids(fmt_node);
        let mut arg_kinds = Vec::with_capacity(kids.len());
        for &c in &kids {
            let at = self.ety(c)?;
            let Some(ak) = self.classify_fast_fmt_arg(at, string_ty) else {
                return Ok(None);
            };
            arg_kinds.push(ak);
        }
        let mut n_ints = 0usize;
        let mut need_string_deref = false;
        for piece in &rec.pieces {
            if let Piece::Arg(p) = piece {
                let Some(&ak) = arg_kinds.get(p.arg as usize) else {
                    return Ok(None);
                };
                if !placeholder_fast_ok(p, ak) {
                    return Ok(None);
                }
                match ak {
                    FastArgKind::Int { .. } => {
                        n_ints += 1;
                        if n_ints > FAST_FMT_MAX_INTS {
                            return Ok(None);
                        }
                    }
                    FastArgKind::String { .. } => need_string_deref = true,
                    _ => {}
                }
            }
        }
        let string_deref_tr = if need_string_deref {
            let deref_tr = self.cx.sess.lang.deref;
            if deref_tr == 0 {
                return Ok(None);
            }
            Some(self.cx.trait_fn(deref_tr, "deref")?)
        } else {
            None
        };
        let default_fn = if is_format_fn {
            let Some(default_tr) = self.cx.f.def("core::default::Default") else {
                return Ok(None);
            };
            Some(self.cx.trait_fn(default_tr, "default")?)
        } else {
            None
        };

        // --- All preconditions verified: emit zero-overhead direct lowering preserving exact Rust eval order! ---
        // 1. For `write_fmt`, evaluate receiver first (before format arguments); for `format!`, evaluate format
        //    arguments first (before creating the result `String`).
        let mut buf_ptr_opt: Option<Slot> = None;
        if is_write_fmt {
            let (rv, _) = self.expr_t(argn[0])?;
            let mut p = self.sc(rv, TY_PTR)?;
            if n_buf_derefs == 1 {
                let p2 = self.tmp(TY_PTR);
                self.b.load(TY_PTR, p2, p, 0);
                p = p2;
            }
            buf_ptr_opt = Some(p);
        }

        // 2. Evaluate all format argument expressions once, left-to-right.
        let mut arg_pls = Vec::with_capacity(kids.len());
        for &c in &kids {
            let (pl, _) = self.place_adj(c)?;
            arg_pls.push(pl);
        }
        if let Some(seg) = call_site {
            self.site = seg;
        }

        let str_ty = self.cx.tcx().mk(tk::STR, 0, 0);
        let ref_str_ty = self.cx.tcx().mk(tk::REF, str_ty, 0);
        let ref_string_ty = self.cx.tcx().mk(tk::REF, string_ty, 0);
        let char_ty = concorde_ty::consts::ty::CHAR;

        let mut owned_buf: Option<(Pl, usize)> = None;
        let buf_ptr = match buf_ptr_opt {
            Some(p) => p,
            None => {
                let s_val = self.call_def(default_fn.unwrap(), vec![string_ty], vec![], string_ty)?;
                let stl = self.tl(string_ty)?;
                let bpl = match rdst {
                    Some(d) => {
                        self.store_v(d, s_val, &stl);
                        d
                    }
                    None => self.v_place(s_val, &stl),
                };
                let mark = self.arg_ents.len();
                self.hold_part(bpl, string_ty, false);
                owned_buf = Some((bpl, mark));
                self.addr(bpl)
            }
        };

        let int_buf_ptr = if n_ints > 0 {
            let bpl = self.obj(24, 8);
            Some(self.addr(bpl))
        } else {
            None
        };

        // 3. Emit each template piece directly into `String`.
        for piece in &rec.pieces {
            match piece {
                Piece::Lit(s) => {
                    if !s.is_empty() {
                        self.fast_push_lit(buf_ptr, s.as_bytes(), write_str_tr, string_ty, ref_mut_string_ty, ref_str_ty, fmt_result_ty)?;
                    }
                }
                Piece::Arg(p) => {
                    let idx = p.arg as usize;
                    let pl = arg_pls[idx];
                    match arg_kinds[idx] {
                        FastArgKind::Str { n_derefs } => {
                            let (data, len) = if n_derefs == 0 {
                                let len = pl.meta.ok_or("unsized str format arg without metadata")?;
                                (self.addr(pl), len)
                            } else {
                                let fp = self.peel_thin_refs(pl, n_derefs - 1);
                                self.load_fat(fp)
                            };
                            let sv = self.fat_v(data, len);
                            self.call_def(
                                write_str_tr,
                                vec![string_ty],
                                vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (sv, ref_str_ty)],
                                fmt_result_ty,
                            )?;
                        }
                        FastArgKind::String { n_derefs } => {
                            let sp = self.peel_thin_refs(pl, n_derefs);
                            let sptr = self.addr(sp);
                            let sv = self.call_def(
                                string_deref_tr.unwrap(),
                                vec![string_ty],
                                vec![(V::Sc(sptr, TY_PTR), ref_string_ty)],
                                ref_str_ty,
                            )?;
                            self.call_def(
                                write_str_tr,
                                vec![string_ty],
                                vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (sv, ref_str_ty)],
                                fmt_result_ty,
                            )?;
                        }
                        FastArgKind::Bool { n_derefs } => {
                            let bp = self.peel_thin_refs(pl, n_derefs);
                            let b = self.ld(bp, TY_I8);
                            let false_blk = self.b.new_block();
                            let done_blk = self.b.new_block();
                            self.b.jmp_z(b, false_blk);
                            self.fast_push_lit(buf_ptr, b"true", write_str_tr, string_ty, ref_mut_string_ty, ref_str_ty, fmt_result_ty)?;
                            self.goto(done_blk);
                            self.b.place(false_blk);
                            self.fast_push_lit(buf_ptr, b"false", write_str_tr, string_ty, ref_mut_string_ty, ref_str_ty, fmt_result_ty)?;
                            self.goto(done_blk);
                            self.b.place(done_blk);
                        }
                        FastArgKind::Char { n_derefs } => {
                            let cp = self.peel_thin_refs(pl, n_derefs);
                            let ch = self.ld(cp, TY_I32);
                            self.call_def(
                                write_char_tr,
                                vec![string_ty],
                                vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (V::Sc(ch, TY_I32), char_ty)],
                                fmt_result_ty,
                            )?;
                        }
                        FastArgKind::Int { ir_ty, signed, n_derefs } => {
                            let ip = self.peel_thin_refs(pl, n_derefs);
                            let val = self.ld(ip, ir_ty);
                            let radix_hex = match p.trait_ {
                                FmtTrait::LowerHex => Some(false),
                                FmtTrait::UpperHex => Some(true),
                                _ => None,
                            };
                            self.fast_push_int(
                                buf_ptr,
                                int_buf_ptr.unwrap(),
                                val,
                                ir_ty,
                                signed,
                                radix_hex,
                                write_str_tr,
                                string_ty,
                                ref_mut_string_ty,
                                ref_str_ty,
                                fmt_result_ty,
                            )?;
                        }
                    }
                }
            }
        }

        // 4. Return `Result::Ok(())` for `write_fmt` or the completed `String` for `format!`.
        if let Some((bpl, mark)) = owned_buf {
            self.arg_ents.truncate(mark);
            let stl = self.tl(string_ty)?;
            Ok(Some(self.load_v(bpl, &stl)))
        } else {
            let rtl = self.tl(ret)?;
            let rpl = self.obj(rtl.size, rtl.align);
            self.set_variant(rpl, ret, 0)?;
            Ok(Some(self.load_v(rpl, &rtl)))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fast_push_lit(
        &mut self,
        buf_ptr: Slot,
        bytes: &[u8],
        write_str_tr: u32,
        string_ty: u32,
        ref_mut_string_ty: u32,
        ref_str_ty: u32,
        fmt_result_ty: u32,
    ) -> R<()> {
        let off = self.cx.rodata(self.b.m, bytes);
        let p = self.tmp(TY_PTR);
        self.b.global_addr(p, true, off);
        let len = self.konst(TY_I64, bytes.len() as u64);
        let sv = self.fat_v(p, len);
        self.call_def(
            write_str_tr,
            vec![string_ty],
            vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (sv, ref_str_ty)],
            fmt_result_ty,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fast_push_int(
        &mut self,
        buf_ptr: Slot,
        int_buf_ptr: Slot,
        val: Slot,
        ir_ty: u8,
        signed: bool,
        radix_hex: Option<bool>,
        write_str_tr: u32,
        string_ty: u32,
        ref_mut_string_ty: u32,
        ref_str_ty: u32,
        fmt_result_ty: u32,
    ) -> R<()> {
        let u = self.tmp(TY_I64);
        let is_signed_dec = signed && radix_hex.is_none();
        if ir_ty == TY_I64 {
            self.b.copy(TY_I64, u, val);
        } else {
            self.b.op(if is_signed_dec { OP_SEXT } else { OP_ZEXT }, TY_I64, ir_ty as u16, u, val, 0);
        }
        let is_neg = if is_signed_dec {
            let neg_flag = self.tmp(TY_I8);
            self.b.konst(TY_I8, neg_flag, 0);
            let neg_blk = self.b.new_block();
            let after_neg = self.b.new_block();
            self.b.op(OP_JMP_SLT, TY_I64, 1, neg_blk.0, u, 0);
            self.goto(after_neg);
            self.b.place(neg_blk);
            self.b.konst(TY_I8, neg_flag, 1);
            self.b.op(OP_NEG, TY_I64, 0, u, u, 0);
            self.goto(after_neg);
            self.b.place(after_neg);
            Some(neg_flag)
        } else {
            None
        };

        let pos = self.tmp(TY_I64);
        self.b.konst(TY_I64, pos, 24);
        let loop_blk = self.b.new_block();
        if let Some(upper) = radix_hex {
            let hex_off = self.cx.rodata(self.b.m, if upper { b"0123456789ABCDEF" } else { b"0123456789abcdef" });
            let hex_tbl = self.tmp(TY_PTR);
            self.b.global_addr(hex_tbl, true, hex_off);
            self.goto(loop_blk);
            self.b.place(loop_blk);
            let nib = self.tmp(TY_I64);
            self.b.imm(OP_ANDI, TY_I64, nib, u, 15);
            let hp = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 0, hp, hex_tbl, nib);
            let ch8 = self.tmp(TY_I8);
            self.b.load(TY_I8, ch8, hp, 0);
            self.b.imm(OP_SUBI, TY_I64, pos, pos, 1);
            let p = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 0, p, int_buf_ptr, pos);
            self.b.store(TY_I8, p, ch8, 0);
            self.b.imm(OP_LSHRI, TY_I64, u, u, 4);
            self.b.op(OP_JMP_NE, TY_I64, 1, loop_blk.0, u, 0);
        } else {
            let ten = self.konst(TY_I64, 10);
            self.goto(loop_blk);
            self.b.place(loop_blk);
            let q = self.b.bin_new(OP_UDIV, TY_I64, u, ten);
            let q10 = self.b.bin_new(OP_MUL, TY_I64, q, ten);
            let rem = self.b.bin_new(OP_SUB, TY_I64, u, q10);
            let ch = self.tmp(TY_I64);
            self.b.imm(OP_ADDI, TY_I64, ch, rem, b'0' as u32);
            let ch8 = self.tmp(TY_I8);
            self.b.op(OP_TRUNC, TY_I8, 0, ch8, ch, 0);
            self.b.imm(OP_SUBI, TY_I64, pos, pos, 1);
            let p = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 0, p, int_buf_ptr, pos);
            self.b.store(TY_I8, p, ch8, 0);
            self.b.copy(TY_I64, u, q);
            self.b.op(OP_JMP_NE, TY_I64, 1, loop_blk.0, u, 0);
        }

        if let Some(neg_flag) = is_neg {
            let skip_minus = self.b.new_block();
            self.b.jmp_z(neg_flag, skip_minus);
            self.b.imm(OP_SUBI, TY_I64, pos, pos, 1);
            let minus = self.konst(TY_I8, b'-' as u64);
            let p = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 0, p, int_buf_ptr, pos);
            self.b.store(TY_I8, p, minus, 0);
            self.goto(skip_minus);
            self.b.place(skip_minus);
        }

        let start = self.tmp(TY_PTR);
        self.b.op(OP_PTRIDX, TY_I64, 0, start, int_buf_ptr, pos);
        let c24 = self.konst(TY_I64, 24);
        let len = self.b.bin_new(OP_SUB, TY_I64, c24, pos);
        let sv = self.fat_v(start, len);
        self.call_def(
            write_str_tr,
            vec![string_ty],
            vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (sv, ref_str_ty)],
            fmt_result_ty,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ph(trait_: FmtTrait) -> Placeholder {
        Placeholder {
            arg: 0,
            trait_,
            fill: ' ',
            align: 0,
            flags: 0,
            width: Count::None,
            precision: Count::None,
        }
    }

    #[test]
    fn fast_fmt_placeholder_eligibility_guards_specs_and_traits() {
        let int_k = FastArgKind::Int { ir_ty: TY_I64, signed: true, n_derefs: 0 };
        let str_k = FastArgKind::Str { n_derefs: 1 };
        assert!(placeholder_fast_ok(&mk_ph(FmtTrait::Display), int_k));
        assert!(placeholder_fast_ok(&mk_ph(FmtTrait::LowerHex), int_k));
        assert!(placeholder_fast_ok(&mk_ph(FmtTrait::UpperHex), int_k));
        assert!(!placeholder_fast_ok(&mk_ph(FmtTrait::Debug), int_k));
        assert!(placeholder_fast_ok(&mk_ph(FmtTrait::Display), str_k));
        assert!(!placeholder_fast_ok(&mk_ph(FmtTrait::LowerHex), str_k));

        let mut padded = mk_ph(FmtTrait::Display);
        padded.width = Count::Lit(8);
        assert!(!placeholder_fast_ok(&padded, int_k), "width spec must fall back to core::fmt");

        let mut alt = mk_ph(FmtTrait::LowerHex);
        alt.flags = 4; // `#`
        assert!(!placeholder_fast_ok(&alt, int_k), "alternate `#` flag must fall back to core::fmt");
    }
}
