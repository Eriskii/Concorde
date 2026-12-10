//! `format_args!` (`E_FORMAT_ARGS`, concorde-expand `FORMAT.md`) to a `core::fmt::Arguments` value in rustc 1.99's
//! encoding (`core/src/fmt/mod.rs`): a literal-only template is a `&'static str` with `args = len << 1 | 1`; otherwise
//! a byte template (length-prefixed pieces, placeholders `0xC0 | fields`, a final 0) and an array of `rt::Argument`s,
//! one per placeholder in order (a borrow of the argument plus its trait's `fmt`), then the `usize` counts that
//! dynamic widths and precisions read.

use crate::R;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use crate::inst::Key;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;
use concorde_expand::builtins::format::{Count, FmtTrait, Piece, Placeholder};
use concorde_ty::solve_cpu::Instance;

const WIDTH_FLAG: u32 = 1 << 27;
const PRECISION_FLAG: u32 = 1 << 28;
const ALIGN_UNKNOWN: u32 = 3 << 29;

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
                if let Count::Arg(a) = *c {
                    if !counts.contains(&a) {
                        counts.push(a);
                    }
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
            let v = self.tmp(TY_I64);
            self.b.load(TY_I64, v, vp, 0);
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
        let m = fns.into_iter().find(|&d| self.cx.name_of(d) == "fmt").ok_or_else(|| format!("no {path}::fmt"))?;
        let key = match self.cx.lc.tcx.solver.resolve_instance(m, &[t], 0) {
            Instance::Item { def, args } => Key::item(def, args),
            other => return Err(format!("{path}::fmt for {}: {other:?}", self.cx.show(t))),
        };
        let f = self.cx.func_id(self.b.m, key);
        let d = self.tmp(TY_PTR);
        self.b.func_addr(d, f);
        Ok(d)
    }
}
