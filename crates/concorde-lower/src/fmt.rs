//! `format_args!` (`E_FORMAT_ARGS`, concorde-expand `FORMAT.md`) to a `core::fmt::Arguments` value in rustc 1.99's
//! encoding (`core/src/fmt/mod.rs`): a literal-only template is a `&'static str` with `args = len << 1 | 1`; otherwise
//! a byte template (length-prefixed pieces, placeholders `0xC0 | fields`, a final 0) and an array of `rt::Argument`s,
//! one per placeholder in order (a borrow of the argument plus its trait's `fmt`), then the `usize` counts that
//! dynamic widths and precisions read.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use crate::shared::StringFastLayout;
use concorde_check::ast::k;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_expand::builtins::format::{Count, FmtTrait, Piece, Placeholder};
use concorde_layout::abi::{Integer, Primitive, Scalar};
use concorde_layout::data::BackendRepr;
use concorde_layout::tycx::{AdtKind, Kind};
use concorde_resolve::consts::dk;
use concorde_ty::consts::{tk, ty};
use concorde_ty::solve_cpu::world::NS_VALUE;
use concorde_ty::solve_cpu::{Instance, simp_of};

const WIDTH_FLAG: u32 = 1 << 27;
const PRECISION_FLAG: u32 = 1 << 28;
const ALIGN_UNKNOWN: u32 = 3 << 29;
const FAST_FMT_MAX_PIECES: usize = 24;
const FAST_FMT_MAX_INTS: usize = 8;
const DIRECT_FMT_MAX_CONST_BYTES: u64 = 1 << 20;
const DEC_PAIRS: &[u8; 200] = b"\
    00010203040506070809\
    10111213141516171819\
    20212223242526272829\
    30313233343536373839\
    40414243444546474849\
    50515253545556575859\
    60616263646566676869\
    70717273747576777879\
    80818283848586878889\
    90919293949596979899";

#[derive(Clone, Copy)]
enum MaxNeed {
    Const(u64),
    Slot(Slot),
}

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

/// Compile-time upper bound on bytes written by a non-string placeholder (`Bool` or `Int`); returns `None` for
/// dynamic-length `Str`/`String` or fallback `Char`.
#[inline]
fn placeholder_max_const_bytes(p: &Placeholder, kind: FastArgKind) -> Option<u64> {
    match kind {
        FastArgKind::Bool { .. } => Some(5),
        FastArgKind::Int { ir_ty, signed, .. } => match p.trait_ {
            FmtTrait::LowerHex | FmtTrait::UpperHex => Some(match ir_ty {
                TY_I8 => 2,
                TY_I16 => 4,
                TY_I32 => 8,
                _ => 16,
            }),
            FmtTrait::Display => Some(match (ir_ty, signed) {
                (TY_I8, false) => 3,
                (TY_I8, true) => 4,
                (TY_I16, false) => 5,
                (TY_I16, true) => 6,
                (TY_I32, false) => 10,
                (TY_I32, true) => 11,
                _ => 20,
            }),
            _ => None,
        },
        FastArgKind::Str { .. } | FastArgKind::String { .. } | FastArgKind::Char { .. } => None,
    }
}

/// Splits a short literal (`<= 16` B) into descending little-endian `(offset, ir_ty, value)` chunks (`8 -> 4 -> 2 -> 1`).
/// Descending order from offset 0 guarantees every chunk's offset is naturally aligned to its store width for ARM64
/// scaled `str` immediates (`K_LDST*`).
fn lit_le_chunks(bytes: &[u8]) -> Vec<(u32, u8, u64)> {
    let mut out = Vec::with_capacity(4);
    let mut off = 0usize;
    let n = bytes.len();
    while n - off >= 8 {
        let v = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
        out.push((off as u32, TY_I64, v));
        off += 8;
    }
    if n - off >= 4 {
        let v = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as u64;
        out.push((off as u32, TY_I32, v));
        off += 4;
    }
    if n - off >= 2 {
        let v = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as u64;
        out.push((off as u32, TY_I16, v));
        off += 2;
    }
    if n - off == 1 {
        out.push((off as u32, TY_I8, bytes[off] as u64));
    }
    out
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
        let mut has_char = false;
        let mut const_bytes = 0u64;
        let mut const_overflow = false;
        for piece in &rec.pieces {
            match piece {
                Piece::Lit(s) => match const_bytes.checked_add(s.len() as u64) {
                    Some(v) => const_bytes = v,
                    None => const_overflow = true,
                },
                Piece::Arg(p) => {
                    let Some(&ak) = arg_kinds.get(p.arg as usize) else {
                        return Ok(None);
                    };
                    if !placeholder_fast_ok(p, ak) {
                        return Ok(None);
                    }
                    if let Some(b) = placeholder_max_const_bytes(p, ak) {
                        match const_bytes.checked_add(b) {
                            Some(v) => const_bytes = v,
                            None => const_overflow = true,
                        }
                    }
                    match ak {
                        FastArgKind::Int { .. } => {
                            n_ints += 1;
                            if n_ints > FAST_FMT_MAX_INTS {
                                return Ok(None);
                            }
                        }
                        FastArgKind::String { .. } => need_string_deref = true,
                        FastArgKind::Char { .. } => has_char = true,
                        _ => {}
                    }
                }
            }
        }
        let direct_layout = if !has_char && !const_overflow && const_bytes <= DIRECT_FMT_MAX_CONST_BYTES {
            self.string_fast_layout(string_ty)?
        } else {
            None
        };
        let string_deref_tr = if direct_layout.is_none() && need_string_deref {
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
        let char_ty = ty::CHAR;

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

        // 3. Emit template pieces directly into `String`: zero-call single-reserve buffer write when `String` layout
        //    is verified and no `Char` placeholder is present; otherwise fall back to `<String as Write>::write_str`.
        if let Some(layout) = direct_layout {
            self.emit_direct_string_fmt(
                layout,
                buf_ptr,
                ref_mut_string_ty,
                &rec.pieces,
                &arg_kinds,
                &arg_pls,
                const_bytes,
                int_buf_ptr,
            )?;
        } else {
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

    /// Returns the dynamically verified `alloc::string::String` byte-buffer layout `(ptr_off, cap_off, len_off)` and
    /// `String::reserve` def (computed once per build and cached in `Shared`).
    fn string_fast_layout(&mut self, string_ty: u32) -> R<Option<StringFastLayout>> {
        if let Some(&cached) = self.cx.sh.string_fast_layout.get() {
            return Ok(cached);
        }
        let computed = self.resolve_string_fast_layout(string_ty)?;
        let _ = self.cx.sh.string_fast_layout.set(computed);
        Ok(computed)
    }

    /// Collects `(field_name, byte_offset, field_ty)` for every non-ZST field of a single-variant struct `t`.
    fn named_non_zst_fields(&mut self, t: u32) -> R<Option<Vec<(String, u32, u32)>>> {
        if self.cx.tkind(t) != tk::ADT {
            return Ok(None);
        }
        if !matches!(self.cx.kind_of(t), Kind::Adt(a) if a.kind == AdtKind::Struct && a.variants.len() == 1) {
            return Ok(None);
        }
        let def = self.cx.ent(t)[1];
        let Some(fdefs) = self.cx.f.fields.get(&def).cloned() else {
            return Ok(None);
        };
        let ftys = self.field_tys(t, 0)?;
        if fdefs.len() != ftys.len() {
            return Ok(None);
        }
        let tl = self.tl(t)?;
        let mut out = Vec::new();
        for (fi, (&fd, &ft)) in fdefs.iter().zip(&ftys).enumerate() {
            let ftl = self.tl(ft)?;
            if ftl.size == 0 {
                continue;
            }
            let off = self.field_off(&tl, 0, fi)?;
            out.push((self.cx.name_str(fd).to_string(), off, ft));
        }
        Ok(Some(out))
    }

    /// Unwraps nested 8-byte single-non-ZST-field wrapper structs (`Unique<u8> -> NonNull<u8> -> *const u8`,
    /// `Cap -> UsizeNoHighBit -> usize`) verifying offset `0` and `(size=8, align=8)` at every step.
    fn unwrap_single_field_leaf(&mut self, mut t: u32) -> R<Option<u32>> {
        for _ in 0..8 {
            let tl = self.tl(t)?;
            if tl.size != 8 || tl.align != 8 {
                return Ok(None);
            }
            if self.cx.tkind(t) != tk::ADT {
                return Ok(Some(t));
            }
            if !matches!(self.cx.kind_of(t), Kind::Adt(a) if a.kind == AdtKind::Struct && a.variants.len() == 1) {
                return Ok(None);
            }
            let tys = self.field_tys(t, 0)?;
            let mut non_zst: Option<(usize, u32)> = None;
            for (fi, &ft) in tys.iter().enumerate() {
                if self.tl(ft)?.size == 0 {
                    continue;
                }
                if non_zst.is_some() {
                    return Ok(None);
                }
                non_zst = Some((fi, ft));
            }
            let Some((fi, ft)) = non_zst else {
                return Ok(None);
            };
            if self.field_off(&tl, 0, fi)? != 0 {
                return Ok(None);
            }
            t = ft;
        }
        Ok(None)
    }

    /// Resolves inherent `alloc::string::String::reserve(&mut self, additional: usize) -> ()`.
    fn find_string_reserve(&mut self, string_ty: u32) -> R<Option<u32>> {
        let simp = simp_of(self.cx.tcx(), string_ty);
        let Some(recs) = self.cx.f.inherent.get(&simp).cloned() else {
            return Ok(None);
        };
        let Some(sym) = self.cx.f.syms.iter().position(|s| s == "reserve") else {
            return Ok(None);
        };
        let key = NS_VALUE | ((sym as u32) & 0x7FFF_FFFF);
        for r in recs {
            let imp = self.cx.w.impls[r as usize].def;
            if self.cx.w.gen_total[imp as usize] != 0 {
                continue;
            }
            let Some(&item) = self.cx.w.assoc.get(&(imp, key)) else {
                continue;
            };
            if self.cx.w.kind(item) != dk::ASSOC_FN || self.cx.w.gen_total[item as usize] != 0 {
                continue;
            }
            let sig = self.cx.w.ty_of[item as usize];
            if sig == 0 || self.cx.tkind(sig) != tk::FN_PTR {
                continue;
            }
            let sig = self.cx.mono(sig, &[])?;
            let sig_l = self.cx.ent(sig)[1];
            let l = self.cx.list(sig_l);
            if l.len() != 4 {
                continue;
            }
            let ret_is_unit = if l[3] == ty::UNIT {
                true
            } else if self.cx.tkind(l[3]) == tk::TUPLE {
                let u_l = self.cx.ent(l[3])[1];
                self.cx.list(u_l).is_empty()
            } else {
                false
            };
            if self.cx.tkind(l[1]) == tk::REF_MUT
                && self.cx.pointee(l[1]) == Some(string_ty)
                && self.cx.tint(l[2]) == Some((TY_I64, false))
                && ret_is_unit
            {
                return Ok(Some(item));
            }
        }
        Ok(None)
    }

    /// Dynamically discovers `(ptr_off, cap_off, len_off)` of `alloc::string::String` (`Vec<u8>`) via `LayoutCx`
    /// without hardcoding struct field order, and verifies `String::reserve(&mut self, usize)` exists.
    fn resolve_string_fast_layout(&mut self, string_ty: u32) -> R<Option<StringFastLayout>> {
        let stl = self.tl(string_ty)?;
        if stl.size != 24 || stl.align != 8 {
            return Ok(None);
        }
        // `String { vec: Vec<u8> }`.
        let Some(s_fields) = self.named_non_zst_fields(string_ty)? else {
            return Ok(None);
        };
        if s_fields.len() != 1 || s_fields[0].0 != "vec" {
            return Ok(None);
        }
        let (off_vec, vec_ty) = (s_fields[0].1, s_fields[0].2);

        // `Vec<u8> { buf: RawVec<u8>, len: usize }`.
        let Some(v_fields) = self.named_non_zst_fields(vec_ty)? else {
            return Ok(None);
        };
        if v_fields.len() != 2 {
            return Ok(None);
        }
        let Some((_, off_buf, buf_ty)) = v_fields.iter().find(|f| f.0 == "buf") else {
            return Ok(None);
        };
        let (off_buf, buf_ty) = (*off_buf, *buf_ty);
        let Some((_, off_len, len_ty)) = v_fields.iter().find(|f| f.0 == "len") else {
            return Ok(None);
        };
        let (off_len, len_ty) = (*off_len, *len_ty);
        if self.cx.tint(len_ty) != Some((TY_I64, false)) {
            return Ok(None);
        }

        // `RawVec<u8> { inner: RawVecInner, .. }` or direct `RawVec { ptr, cap, .. }`.
        let Some(b_fields) = self.named_non_zst_fields(buf_ty)? else {
            return Ok(None);
        };
        let (base_off, r_fields) = if b_fields.len() == 1 && b_fields[0].0 == "inner" {
            let Some(inner_fields) = self.named_non_zst_fields(b_fields[0].2)? else {
                return Ok(None);
            };
            (off_vec + off_buf + b_fields[0].1, inner_fields)
        } else {
            (off_vec + off_buf, b_fields)
        };
        if r_fields.len() != 2 {
            return Ok(None);
        }
        let Some((_, off_ptr, ptr_ty)) = r_fields.iter().find(|f| f.0 == "ptr") else {
            return Ok(None);
        };
        let (off_ptr, ptr_ty) = (*off_ptr, *ptr_ty);
        let Some((_, off_cap, cap_ty)) = r_fields.iter().find(|f| f.0 == "cap") else {
            return Ok(None);
        };
        let (off_cap, cap_ty) = (*off_cap, *cap_ty);

        // Verify `ptr` unwraps to a raw pointer and `cap` unwraps to an unshifted `0`-based `usize` (`UsizeNoHighBit`).
        let Some(ptr_leaf) = self.unwrap_single_field_leaf(ptr_ty)? else {
            return Ok(None);
        };
        if !matches!(self.cx.tkind(ptr_leaf), tk::PTR_CONST | tk::PTR_MUT) {
            return Ok(None);
        }
        let Some(cap_leaf) = self.unwrap_single_field_leaf(cap_ty)? else {
            return Ok(None);
        };
        if self.cx.tint(cap_leaf) != Some((TY_I64, false)) {
            return Ok(None);
        }
        let cap_tl = self.tl(cap_ty)?;
        let cap_is_unshifted_usize = matches!(
            cap_tl.l.backend_repr,
            BackendRepr::Scalar(Scalar::Initialized {
                value: Primitive::Int(Integer::I64, false),
                valid_range,
            }) if valid_range.start == 0
        );
        if !cap_is_unshifted_usize {
            return Ok(None);
        }

        let ptr_off = base_off + off_ptr;
        let cap_off = base_off + off_cap;
        let len_off = off_vec + off_len;
        if ptr_off >= 24
            || cap_off >= 24
            || len_off >= 24
            || ptr_off % 8 != 0
            || cap_off % 8 != 0
            || len_off % 8 != 0
            || ptr_off == cap_off
            || ptr_off == len_off
            || cap_off == len_off
        {
            return Ok(None);
        }
        let Some(reserve_def) = self.find_string_reserve(string_ty)? else {
            return Ok(None);
        };
        Ok(Some(StringFastLayout { ptr_off, cap_off, len_off, reserve_def }))
    }

    /// Zero-call single-reserve direct buffer formatting into `alloc::string::String`:
    /// 1. Pre-loads dynamic `Str`/`String` `(ptr, len)` pairs and computes `max_need = const_bytes + sum(dyn_lens)`.
    /// 2. Checks `cur_cap - cur_len < max_need` -> cold `String::reserve(buf_ptr, max_need)`.
    /// 3. Loads post-reserve `data_ptr`, writes every literal/bool/str/int directly into `data_ptr + cur_len` with
    ///    zero function calls on the hot path, and writes `buf_ptr.len` once at the end.
    #[allow(clippy::too_many_arguments)]
    fn emit_direct_string_fmt(
        &mut self,
        layout: StringFastLayout,
        buf_ptr: Slot,
        ref_mut_string_ty: u32,
        pieces: &[Piece],
        arg_kinds: &[FastArgKind],
        arg_pls: &[Pl],
        const_bytes: u64,
        int_buf_ptr: Option<Slot>,
    ) -> R<()> {
        let mut preloaded_strs: Vec<Option<(Slot, Slot)>> = vec![None; arg_pls.len()];
        let mut dyn_lens: Vec<Slot> = Vec::new();
        for piece in pieces {
            if let Piece::Arg(p) = piece {
                let idx = p.arg as usize;
                match arg_kinds[idx] {
                    FastArgKind::Str { n_derefs } => {
                        let pair = match preloaded_strs[idx] {
                            Some(x) => x,
                            None => {
                                let pl = arg_pls[idx];
                                let x = if n_derefs == 0 {
                                    let len = pl.meta.ok_or("unsized str format arg without metadata")?;
                                    (self.addr(pl), len)
                                } else {
                                    let fp = self.peel_thin_refs(pl, n_derefs - 1);
                                    self.load_fat(fp)
                                };
                                preloaded_strs[idx] = Some(x);
                                x
                            }
                        };
                        dyn_lens.push(pair.1);
                    }
                    FastArgKind::String { n_derefs } => {
                        let pair = match preloaded_strs[idx] {
                            Some(x) => x,
                            None => {
                                let sp = self.peel_thin_refs(arg_pls[idx], n_derefs);
                                let sptr = self.addr(sp);
                                let data = self.tmp(TY_PTR);
                                self.b.load(TY_PTR, data, sptr, layout.ptr_off);
                                let len = self.tmp(TY_I64);
                                self.b.load(TY_I64, len, sptr, layout.len_off);
                                preloaded_strs[idx] = Some((data, len));
                                (data, len)
                            }
                        };
                        dyn_lens.push(pair.1);
                    }
                    _ => {}
                }
            }
        }
        if const_bytes == 0 && dyn_lens.is_empty() {
            return Ok(());
        }

        let max_need = if dyn_lens.is_empty() {
            MaxNeed::Const(const_bytes)
        } else {
            let mut acc = dyn_lens[0];
            for &l in &dyn_lens[1..] {
                acc = self.b.bin_new(OP_ADD, TY_I64, acc, l);
            }
            if const_bytes > 0 {
                if const_bytes < 4096 {
                    let sum = self.tmp(TY_I64);
                    self.b.imm(OP_ADDI, TY_I64, sum, acc, const_bytes as u32);
                    acc = sum;
                } else {
                    let c = self.konst(TY_I64, const_bytes);
                    acc = self.b.bin_new(OP_ADD, TY_I64, acc, c);
                }
            }
            MaxNeed::Slot(acc)
        };

        // Single capacity check -> cold `String::reserve(buf_ptr, max_need)` only when `cap - len < max_need`.
        let cur_len = self.tmp(TY_I64);
        self.b.load(TY_I64, cur_len, buf_ptr, layout.len_off);
        let cur_cap = self.tmp(TY_I64);
        self.b.load(TY_I64, cur_cap, buf_ptr, layout.cap_off);
        let rem = self.b.bin_new(OP_SUB, TY_I64, cur_cap, cur_len);
        let grow_blk = self.b.new_block();
        let fast_blk = self.b.new_block();
        match max_need {
            MaxNeed::Const(n) if n < 4096 => {
                self.b.op(OP_JMP_ULT, TY_I64, 1, grow_blk.0, rem, n as u32);
            }
            MaxNeed::Const(n) => {
                let c = self.konst(TY_I64, n);
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, rem, c, grow_blk);
            }
            MaxNeed::Slot(s) => {
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, rem, s, grow_blk);
            }
        }
        self.goto(fast_blk);

        self.b.place(grow_blk);
        let need_slot = match max_need {
            MaxNeed::Const(n) => self.konst(TY_I64, n),
            MaxNeed::Slot(s) => s,
        };
        let usize_ty = ty::UINT0 + 5;
        self.call_def(
            layout.reserve_def,
            vec![],
            vec![(V::Sc(buf_ptr, TY_PTR), ref_mut_string_ty), (V::Sc(need_slot, TY_I64), usize_ty)],
            ty::UNIT,
        )?;
        self.goto(fast_blk);

        // Hot path: load `data_ptr` AFTER `grow_blk` merges (reserve may reallocate), write every piece directly,
        // and update `buf_ptr.len` once at the end.
        self.b.place(fast_blk);
        let data_ptr = self.tmp(TY_PTR);
        self.b.load(TY_PTR, data_ptr, buf_ptr, layout.ptr_off);
        let dst = self.tmp(TY_PTR);
        self.b.bin(OP_ADD, TY_I64, dst, data_ptr, cur_len);

        for piece in pieces {
            match piece {
                Piece::Lit(s) => {
                    if !s.is_empty() {
                        self.emit_direct_lit(dst, s.as_bytes());
                    }
                }
                Piece::Arg(p) => {
                    let idx = p.arg as usize;
                    match arg_kinds[idx] {
                        FastArgKind::Str { .. } | FastArgKind::String { .. } => {
                            let (src, len) = preloaded_strs[idx].unwrap();
                            self.emit_direct_copy_str(dst, src, len);
                        }
                        FastArgKind::Bool { n_derefs } => {
                            let bp = self.peel_thin_refs(arg_pls[idx], n_derefs);
                            let b = self.ld(bp, TY_I8);
                            let false_blk = self.b.new_block();
                            let done_blk = self.b.new_block();
                            self.b.jmp_z(b, false_blk);
                            self.emit_direct_lit(dst, b"true");
                            self.goto(done_blk);
                            self.b.place(false_blk);
                            self.emit_direct_lit(dst, b"false");
                            self.goto(done_blk);
                            self.b.place(done_blk);
                        }
                        FastArgKind::Int { ir_ty, signed, n_derefs } => {
                            let ip = self.peel_thin_refs(arg_pls[idx], n_derefs);
                            let val = self.ld(ip, ir_ty);
                            let radix_hex = match p.trait_ {
                                FmtTrait::LowerHex => Some(false),
                                FmtTrait::UpperHex => Some(true),
                                _ => None,
                            };
                            self.emit_direct_int(dst, int_buf_ptr.unwrap(), val, ir_ty, signed, radix_hex);
                        }
                        FastArgKind::Char { .. } => unreachable!("Char uses write_char_tr fallback"),
                    }
                }
            }
        }

        let new_len = self.b.bin_new(OP_SUB, TY_I64, dst, data_ptr);
        self.b.store(TY_I64, buf_ptr, new_len, layout.len_off);
        Ok(())
    }

    /// Writes constant literal bytes directly to `dst` and advances `dst += bytes.len()`.
    /// Uses direct little-endian `OP_STORE` chunks for `<= 16` B (zero rodata, zero calls), inline `OP_MEMCPY` for
    /// `17..=256` B, and `_memcpy` for larger literals.
    fn emit_direct_lit(&mut self, dst: Slot, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if bytes.len() <= 16 {
            for (off, ir_ty, val) in lit_le_chunks(bytes) {
                let c = self.konst(ir_ty, val);
                self.b.store(ir_ty, dst, c, off);
            }
        } else {
            let off = self.cx.rodata(self.b.m, bytes);
            let src = self.tmp(TY_PTR);
            self.b.global_addr(src, true, off);
            if bytes.len() <= 256 {
                self.b.op(OP_MEMCPY, TY_I8, 0, dst, src, bytes.len() as u32);
            } else {
                let len = self.konst(TY_I64, bytes.len() as u64);
                let imp = self.b.m.import("_memcpy");
                self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, len)], None);
            }
        }
        if bytes.len() < 4096 {
            self.b.imm(OP_ADDI, TY_I64, dst, dst, bytes.len() as u32);
        } else {
            let l = self.konst(TY_I64, bytes.len() as u64);
            self.b.bin(OP_ADD, TY_I64, dst, dst, l);
        }
    }

    /// Copies dynamic `len` bytes from `src` into `dst` and advances `dst += len`:
    /// - `len == 0`: skips cleanly without dereferencing `src` or `dst`.
    /// - `1..=64` B: zero-call inline byte loop (`ldrb`/`strb`, pinned in registers).
    /// - `> 64` B: libc `_memcpy(dst, src, len)`.
    fn emit_direct_copy_str(&mut self, dst: Slot, src: Slot, len: Slot) {
        let loop_init = self.b.new_block();
        let loop_blk = self.b.new_block();
        let done_blk = self.b.new_block();
        self.b.op(OP_JMP_EQ, TY_I64, 1, done_blk.0, len, 0);
        self.b.op(OP_JMP_ULE, TY_I64, 1, loop_init.0, len, 64);

        let imp = self.b.m.import("_memcpy");
        self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, len)], None);
        self.b.bin(OP_ADD, TY_I64, dst, dst, len);
        self.goto(done_blk);

        self.b.place(loop_init);
        let s_cur = self.tmp(TY_PTR);
        self.b.copy(TY_I64, s_cur, src);
        let s_end = self.b.bin_new(OP_ADD, TY_I64, src, len);
        self.goto(loop_blk);

        self.b.place(loop_blk);
        let ch8 = self.tmp(TY_I8);
        self.b.load(TY_I8, ch8, s_cur, 0);
        self.b.store(TY_I8, dst, ch8, 0);
        self.b.imm(OP_ADDI, TY_I64, s_cur, s_cur, 1);
        self.b.imm(OP_ADDI, TY_I64, dst, dst, 1);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, s_cur, s_end, loop_blk);
        self.goto(done_blk);

        self.b.place(done_blk);
    }

    /// Formats an integer backwards into `[p..end_p]` (where `end_p = int_buf_ptr + 24`, max 20 bytes written),
    /// using 2-digit-at-a-time decimal lookup (`DEC_PAIRS`) to halve `UDIV` count, and returns start pointer `p`.
    fn emit_int_into_buf(
        &mut self,
        end_p: Slot,
        val: Slot,
        ir_ty: u8,
        signed: bool,
        radix_hex: Option<bool>,
    ) -> Slot {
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

        let p = self.tmp(TY_PTR);
        self.b.copy(TY_I64, p, end_p);
        if let Some(upper) = radix_hex {
            let hex_off = self.cx.rodata(self.b.m, if upper { b"0123456789ABCDEF" } else { b"0123456789abcdef" });
            let hex_tbl = self.tmp(TY_PTR);
            self.b.global_addr(hex_tbl, true, hex_off);
            let loop_blk = self.b.new_block();
            self.goto(loop_blk);
            self.b.place(loop_blk);
            self.b.imm(OP_SUBI, TY_I64, p, p, 1);
            let nib = self.tmp(TY_I64);
            self.b.imm(OP_ANDI, TY_I64, nib, u, 15);
            let hp = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 0, hp, hex_tbl, nib);
            let ch8 = self.tmp(TY_I8);
            self.b.load(TY_I8, ch8, hp, 0);
            self.b.store(TY_I8, p, ch8, 0);
            self.b.imm(OP_LSHRI, TY_I64, u, u, 4);
            self.b.op(OP_JMP_NE, TY_I64, 1, loop_blk.0, u, 0);
        } else {
            let pairs_off = self.cx.rodata(self.b.m, DEC_PAIRS);
            let pairs_tbl = self.tmp(TY_PTR);
            self.b.global_addr(pairs_tbl, true, pairs_off);
            let hundred = self.konst(TY_I64, 100);
            let loop_blk = self.b.new_block();
            let tail_blk = self.b.new_block();
            let one_blk = self.b.new_block();
            let digits_done = self.b.new_block();

            self.b.op(OP_JMP_ULT, TY_I64, 1, tail_blk.0, u, 100);
            self.goto(loop_blk);

            self.b.place(loop_blk);
            let q = self.b.bin_new(OP_UDIV, TY_I64, u, hundred);
            let q100 = self.b.bin_new(OP_MUL, TY_I64, q, hundred);
            let rem = self.b.bin_new(OP_SUB, TY_I64, u, q100);
            self.b.imm(OP_SUBI, TY_I64, p, p, 2);
            let pp = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 1, pp, pairs_tbl, rem);
            let pair = self.tmp(TY_I16);
            self.b.load(TY_I16, pair, pp, 0);
            self.b.store(TY_I16, p, pair, 0);
            self.b.copy(TY_I64, u, q);
            self.b.op(OP_JMP_ULT, TY_I64, 1, tail_blk.0, u, 100);
            self.goto(loop_blk);

            self.b.place(tail_blk);
            self.b.op(OP_JMP_ULT, TY_I64, 1, one_blk.0, u, 10);
            self.b.imm(OP_SUBI, TY_I64, p, p, 2);
            let tp = self.tmp(TY_PTR);
            self.b.op(OP_PTRIDX, TY_I64, 1, tp, pairs_tbl, u);
            let tpair = self.tmp(TY_I16);
            self.b.load(TY_I16, tpair, tp, 0);
            self.b.store(TY_I16, p, tpair, 0);
            self.goto(digits_done);

            self.b.place(one_blk);
            self.b.imm(OP_SUBI, TY_I64, p, p, 1);
            let ch = self.tmp(TY_I64);
            self.b.imm(OP_ADDI, TY_I64, ch, u, b'0' as u32);
            let ch8 = self.tmp(TY_I8);
            self.b.op(OP_TRUNC, TY_I8, 0, ch8, ch, 0);
            self.b.store(TY_I8, p, ch8, 0);
            self.goto(digits_done);

            self.b.place(digits_done);
        }

        if let Some(neg_flag) = is_neg {
            let skip_minus = self.b.new_block();
            self.b.jmp_z(neg_flag, skip_minus);
            self.b.imm(OP_SUBI, TY_I64, p, p, 1);
            let minus = self.konst(TY_I8, b'-' as u64);
            self.b.store(TY_I8, p, minus, 0);
            self.goto(skip_minus);
            self.b.place(skip_minus);
        }
        p
    }

    /// Writes an integer directly into `dst` (zero function calls) and advances `dst`.
    fn emit_direct_int(
        &mut self,
        dst: Slot,
        int_buf_ptr: Slot,
        val: Slot,
        ir_ty: u8,
        signed: bool,
        radix_hex: Option<bool>,
    ) {
        let end_p = self.tmp(TY_PTR);
        self.b.imm(OP_ADDI, TY_I64, end_p, int_buf_ptr, 24);
        let p = self.emit_int_into_buf(end_p, val, ir_ty, signed, radix_hex);
        let copy_blk = self.b.new_block();
        self.goto(copy_blk);
        self.b.place(copy_blk);
        let ch8 = self.tmp(TY_I8);
        self.b.load(TY_I8, ch8, p, 0);
        self.b.store(TY_I8, dst, ch8, 0);
        self.b.imm(OP_ADDI, TY_I64, p, p, 1);
        self.b.imm(OP_ADDI, TY_I64, dst, dst, 1);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I64, p, end_p, copy_blk);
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
        let end_p = self.tmp(TY_PTR);
        self.b.imm(OP_ADDI, TY_I64, end_p, int_buf_ptr, 24);
        let start = self.emit_int_into_buf(end_p, val, ir_ty, signed, radix_hex);
        let len = self.b.bin_new(OP_SUB, TY_I64, end_p, start);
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

    #[test]
    fn direct_fmt_lit_le_chunks_roundtrip_and_align_every_length_0_to_16() {
        for len in 0..=16usize {
            let src: Vec<u8> = (0..len).map(|i| b'a' + (i as u8)).collect();
            let chunks = lit_le_chunks(&src);
            let mut dst = vec![0u8; len];
            for (off, ir_ty, val) in chunks {
                let sz = 1usize << TY_LOG2[ir_ty as usize];
                assert_eq!(off as usize % sz, 0, "ARM64 scaled store offset must be naturally aligned");
                let bytes = val.to_le_bytes();
                dst[off as usize..off as usize + sz].copy_from_slice(&bytes[..sz]);
            }
            assert_eq!(dst, src, "LE chunks must reconstruct exact literal bytes for len={len}");
        }
    }

    #[test]
    fn direct_fmt_placeholder_max_const_bytes_covers_worst_case_bounds() {
        let cases = [
            (FmtTrait::Display, FastArgKind::Bool { n_derefs: 0 }, Some(5)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I8, signed: false, n_derefs: 0 }, Some(3)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I8, signed: true, n_derefs: 0 }, Some(4)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I16, signed: false, n_derefs: 0 }, Some(5)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I16, signed: true, n_derefs: 0 }, Some(6)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I32, signed: false, n_derefs: 0 }, Some(10)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I32, signed: true, n_derefs: 0 }, Some(11)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I64, signed: false, n_derefs: 0 }, Some(20)),
            (FmtTrait::Display, FastArgKind::Int { ir_ty: TY_I64, signed: true, n_derefs: 0 }, Some(20)),
            (FmtTrait::LowerHex, FastArgKind::Int { ir_ty: TY_I8, signed: true, n_derefs: 0 }, Some(2)),
            (FmtTrait::UpperHex, FastArgKind::Int { ir_ty: TY_I64, signed: false, n_derefs: 0 }, Some(16)),
            (FmtTrait::Display, FastArgKind::Str { n_derefs: 1 }, None),
            (FmtTrait::Display, FastArgKind::String { n_derefs: 0 }, None),
            (FmtTrait::Display, FastArgKind::Char { n_derefs: 0 }, None),
        ];
        for (tr, kind, want) in cases {
            assert_eq!(placeholder_max_const_bytes(&mk_ph(tr), kind), want);
        }
    }
}
