//! Aggregate expressions: tuples, arrays, repeats, struct and variant literals, ranges.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_check::ast::{k, lit};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::tk;

/// The source text of the literal token of node `n` of `tb`.
pub(crate) fn lit_text_of(cx: &crate::cx::Cx<'_>, tb: &concorde_check::typed::TypedBody, n: u32) -> Option<String> {
    let ex = cx.prov.as_ref()?.ex;
    let tok = *tb.body.tok.get(n as usize)? as usize;
    Some(String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(tok)?, *ex.toks.hi.get(tok)?)).into_owned())
}

/// The bits of an `f32` float literal (node `n`, its value as the flat body keeps it `f`): rounded once from its text,
/// as rustc does (`9007199791611905.0` through an `f64` rounds twice, to `9007199000000000`).
pub(crate) fn lit_f32_bits(cx: &crate::cx::Cx<'_>, tb: &concorde_check::typed::TypedBody, n: u32, f: f64) -> u64 {
    let b = lit_text_of(cx, tb, n).and_then(|s| f32_text_bits(&s).or_else(|| crate::quad::float_bits(&s, 23, 8)));
    b.map_or((f as f32).to_bits() as u64, |b| b as u64)
}

/// The bits of an `f64` float literal (node `n`, fallback `f`): parses the literal text directly so integer-form float
/// literals exceeding `u64::MAX` (e.g. `366577337071337140000000000000000f64`) do not saturate through `u64`.
pub(crate) fn lit_f64_bits(cx: &crate::cx::Cx<'_>, tb: &concorde_check::typed::TypedBody, n: u32, f: f64) -> u64 {
    lit_text_of(cx, tb, n).and_then(|s| f64_text_bits(&s)).unwrap_or_else(|| f.to_bits())
}

/// Parses a Rust integer literal token (decimal, `0x`, `0o`, `0b`, with optional `_` separators and type suffix) into
/// its unsigned 128-bit magnitude.
pub(crate) fn parse_int_lit128(raw: &str) -> Option<u128> {
    let text = raw.replace('_', "");
    let (digits, radix) = match text.get(..2) {
        Some("0x" | "0X") => (&text[2..], 16),
        Some("0o" | "0O") => (&text[2..], 8),
        Some("0b" | "0B") => (&text[2..], 2),
        _ => (&text[..], 10),
    };
    let end = digits.find(|c: char| !c.is_digit(radix)).unwrap_or(digits.len());
    u128::from_str_radix(&digits[..end], radix).ok()
}

/// The bits of the `f32` a decimal literal's text names, rounded once (std's parser rounds correctly, as
/// `quad::float_bits` does, at a fraction of its cost: that one works on big integers).
pub(crate) fn f32_text_bits(text: &str) -> Option<u128> {
    let t: String = text.chars().filter(|&c| c != '_').collect();
    let t = t.strip_suffix("f32").unwrap_or(&t);
    if !t.bytes().next()?.is_ascii_digit() {
        return None;
    }
    t.parse::<f32>().ok().map(|x| x.to_bits() as u128)
}

/// The bits of the `f64` a decimal literal's text names (including integer-form literals like `366577...000f64`).
pub(crate) fn f64_text_bits(text: &str) -> Option<u64> {
    let t: String = text.chars().filter(|&c| c != '_').collect();
    let t = t.strip_suffix("f64").unwrap_or(&t);
    if !t.bytes().next()?.is_ascii_digit() {
        return None;
    }
    t.parse::<f64>().ok().map(f64::to_bits)
}

impl Fx<'_, '_, '_> {
    pub fn tuple_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let p = self.dest_or_obj(n, &tl);
        let (kids, mark) = (self.kids(n), self.arg_ents.len());
        for (i, &c) in kids.iter().enumerate() {
            let fp = self.field_pl(p, t, 0, i)?;
            let (v, ft) = self.expr_dest(c, Some(fp))?;
            let ftl = self.tl(ft)?;
            self.store_v(fp, v, &ftl);
            self.hold_part(fp, ft, i + 1 == kids.len());
        }
        self.arg_ents.truncate(mark);
        Ok(self.load_v(p, &tl))
    }

    /// Whether `t` is a pure scalar, array, tuple, or plain single-variant struct of packable types (`pack_const_into`).
    fn is_packable_const_ty(&mut self, t: u32) -> bool {
        self.is_packable_const_ty_d(t, 0)
    }

    fn is_packable_const_ty_d(&mut self, t: u32, depth: u8) -> bool {
        if depth >= 8 {
            return false;
        }
        match self.cx.tkind(t) {
            tk::ARRAY => self.array_parts(t).is_ok_and(|(et, _)| self.is_packable_const_ty_d(et, depth + 1)),
            tk::TUPLE => {
                self.field_tys(t, 0).is_ok_and(|fts| fts.into_iter().all(|ft| self.is_packable_const_ty_d(ft, depth + 1)))
            }
            tk::ADT => {
                let def = self.cx.ent(t)[1];
                self.cx.w.kind(def) == dk::STRUCT
                    && self.field_tys(t, 0).is_ok_and(|fts| {
                        !fts.is_empty() && fts.into_iter().all(|ft| self.is_packable_const_ty_d(ft, depth + 1))
                    })
            }
            _ => {
                self.tl(t).is_ok_and(|tl| tl.sc.is_some_and(|sc| sc != TY_I128)) && !self.is_f16(t) && !self.is_f128(t)
            }
        }
    }

    /// Packs a pure-literal scalar, tuple, or nested array expression directly into pre-zeroed little-endian `dst`
    /// bytes so large lookup tables (e.g. `brotli-decompressor`'s `kBrotliDictionary`, `unicode_names2`'s 13,491-tuple
    /// `NAME2CODE_DISP`) emit 1 rodata blob + 1 copy instead of hundreds of thousands of `OP_CONST`/`OP_STORE` IR ops.
    fn pack_const_into(&mut self, n: u32, t: u32, dst: &mut [u8]) -> R<bool> {
        let mut cur = n;
        loop {
            if self.tb.adj.get(&cur).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&cur) {
                return Ok(false);
            }
            if self.nk(cur) == k::E_PAREN {
                cur = self.kids(cur)[0];
                continue;
            }
            break;
        }
        match self.cx.tkind(t) {
            tk::ARRAY => {
                if self.nk(cur) != k::E_ARRAY {
                    return Ok(false);
                }
                let (et, _) = self.array_parts(t)?;
                let esz = self.tl(et)?.size as usize;
                let kids = self.kids(cur);
                if kids.len().checked_mul(esz) != Some(dst.len()) {
                    return Ok(false);
                }
                for (i, &c) in kids.iter().enumerate() {
                    if !self.pack_const_into(c, et, &mut dst[i * esz..(i + 1) * esz])? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            tk::TUPLE => {
                if self.nk(cur) != k::E_TUPLE {
                    return Ok(false);
                }
                let tl = self.tl(t)?;
                let fts = self.field_tys(t, 0)?;
                let kids = self.kids(cur);
                if kids.len() != fts.len() || tl.size as usize != dst.len() {
                    return Ok(false);
                }
                for (fi, (&c, &ft)) in kids.iter().zip(&fts).enumerate() {
                    let off = self.field_off(&tl, 0, fi)? as usize;
                    let fsz = self.tl(ft)?.size as usize;
                    if !self.pack_const_into(c, ft, &mut dst[off..off + fsz])? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            tk::ADT => {
                let def = self.cx.ent(t)[1];
                if self.cx.w.kind(def) != dk::STRUCT {
                    return Ok(false);
                }
                let tl = self.tl(t)?;
                let fts = self.field_tys(t, 0)?;
                if tl.size as usize != dst.len() {
                    return Ok(false);
                }
                let kids = self.kids(cur);
                if kids.len() != 1 + fts.len() {
                    return Ok(false);
                }
                match self.nk(cur) {
                    k::E_STRUCT => {
                        if self.fl(cur) & (k::F_HAS_BASE | k::F_STRUCT_REST) != 0 {
                            return Ok(false);
                        }
                        let Some(fields) = self.cx.f.fields.get(&def).map(Vec::as_slice) else {
                            return Ok(false);
                        };
                        if fields.len() != fts.len() {
                            return Ok(false);
                        }
                        let mut seen = 0u64;
                        if fields.len() > 64 {
                            return Ok(false);
                        }
                        for &c in &kids[1..] {
                            if self.nk(c) != k::E_FIELD_INIT
                                || self.tb.adj.get(&c).is_some_and(|a| !a.is_empty())
                                || self.tb.coerce_to.contains_key(&c)
                            {
                                return Ok(false);
                            }
                            let ckids = self.kids(c);
                            if ckids.len() != 1 {
                                return Ok(false);
                            }
                            let Some(fi) = self.tb.body.field_pos(c, fields, |f| self.cx.w.defs[f as usize].name)
                            else {
                                return Ok(false);
                            };
                            if seen & (1u64 << fi) != 0 {
                                return Ok(false);
                            }
                            seen |= 1u64 << fi;
                            let off = self.field_off(&tl, 0, fi)? as usize;
                            let ft = fts[fi];
                            let fsz = self.tl(ft)?.size as usize;
                            if !self.pack_const_into(ckids[0], ft, &mut dst[off..off + fsz])? {
                                return Ok(false);
                            }
                        }
                        return Ok(seen.count_ones() as usize == fields.len());
                    }
                    k::E_CALL => {
                        let path = kids[0];
                        let r = self.tb.body.res[path as usize];
                        let cdef = match self.tb.callee.get(&path) {
                            Some(&(d, _)) => d,
                            None if res::class(r) == res::DEF => res::payload(r),
                            None => return Ok(false),
                        };
                        if cdef != def {
                            return Ok(false);
                        }
                        for (fi, (&c, &ft)) in kids[1..].iter().zip(&fts).enumerate() {
                            let off = self.field_off(&tl, 0, fi)? as usize;
                            let fsz = self.tl(ft)?.size as usize;
                            if !self.pack_const_into(c, ft, &mut dst[off..off + fsz])? {
                                return Ok(false);
                            }
                        }
                        return Ok(true);
                    }
                    _ => return Ok(false),
                }
            }
            _ => {}
        }
        let tl = self.tl(t)?;
        let Some(sc) = tl.sc else { return Ok(false) };
        if sc == TY_I128 || self.is_f16(t) || self.is_f128(t) || tl.size as usize != dst.len() {
            return Ok(false);
        }
        let neg = if self.nk(cur) == k::E_UNARY && (self.fl(cur) & k::F_OP_MASK) == k::U_NEG {
            let inner = self.kids(cur)[0];
            if self.tb.adj.get(&inner).is_some_and(|a| !a.is_empty()) || self.tb.coerce_to.contains_key(&inner) {
                return Ok(false);
            }
            cur = inner;
            true
        } else {
            false
        };
        if self.nk(cur) != k::E_LIT {
            return Ok(false);
        }
        let (class, val) = (self.tb.body.lit[cur as usize], self.tb.body.litval[cur as usize]);
        let bits: u64 = match class {
            lit::INT | lit::CHAR | lit::BYTE | lit::BOOL => {
                if sc == TY_F32 || sc == TY_F64 {
                    let f = val as f64;
                    let b = if sc == TY_F32 {
                        lit_f32_bits(self.cx, &self.tb, cur, f)
                    } else {
                        lit_f64_bits(self.cx, &self.tb, cur, f)
                    };
                    if neg { b ^ if sc == TY_F32 { 1 << 31 } else { 1 << 63 } } else { b }
                } else if neg {
                    if self.cx.tkind(t) != tk::INT {
                        return Ok(false);
                    }
                    0u64.wrapping_sub(val)
                } else {
                    val
                }
            }
            lit::FLOAT => {
                let f = f64::from_bits(val);
                let b = if sc == TY_F32 { lit_f32_bits(self.cx, &self.tb, cur, f) } else { f.to_bits() };
                if neg { b ^ if sc == TY_F32 { 1 << 31 } else { 1 << 63 } } else { b }
            }
            _ => return Ok(false),
        };
        dst.copy_from_slice(&bits.to_le_bytes()[..dst.len()]);
        Ok(true)
    }

    pub fn array_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let kids = self.kids(n);
        if kids.is_empty() {
            // `[]`: nothing to store (its element type may be one the checker left open).
            let p = self.obj(0, tl.align);
            return Ok(self.load_v(p, &tl));
        }
        if tl.size >= 16
            && matches!(
                self.nk(kids[0]),
                k::E_LIT | k::E_UNARY | k::E_PAREN | k::E_TUPLE | k::E_ARRAY | k::E_STRUCT | k::E_CALL
            )
            && self.is_packable_const_ty(t)
        {
            let mut stack_buf = [0u8; 256];
            let mut heap_buf = Vec::new();
            let bytes: &mut [u8] = if tl.size <= 256 {
                &mut stack_buf[..tl.size as usize]
            } else {
                heap_buf.resize(tl.size as usize, 0);
                &mut heap_buf
            };
            if self.pack_const_into(n, t, bytes)? {
                let p = self.dest_or_obj(n, &tl);
                let off = self.cx.rodata(self.b.m, bytes);
                let ro = self.tmp(TY_PTR);
                self.b.global_addr(ro, true, off);
                if tl.size > 256 {
                    let kind = self.write_kind(p, tl.size);
                    let dst = self.addr_as(p, kind);
                    let len = self.konst(TY_I64, tl.size as u64);
                    let imp = self.import_c("memcpy");
                    self.b.call_ext(imp, &[(TY_PTR, dst), (TY_PTR, ro), (TY_I64, len)], None);
                } else {
                    self.copy(p, crate::fx::Pl::ptr(ro), tl.size);
                }
                return Ok(self.load_v(p, &tl));
            }
        }
        let (et, _) = self.array_parts(t)?;
        let etl = self.tl(et)?;
        let p = self.dest_or_obj(n, &tl);
        let mark = self.arg_ents.len();
        for (i, &c) in kids.iter().enumerate() {
            let (v, _) = self.expr_dest(c, Some(p.at(i as u32 * etl.size)))?;
            self.store_v(p.at(i as u32 * etl.size), v, &etl);
            self.hold_part(p.at(i as u32 * etl.size), et, i + 1 == kids.len());
        }
        self.arg_ents.truncate(mark);
        Ok(self.load_v(p, &tl))
    }

    pub fn repeat_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let (et, len) = self.array_parts(t)?;
        let etl = self.tl(et)?;
        let p = self.dest_or_obj(n, &tl);
        let op = self.kids(n)[0];
        // (The operand is made in the first element; `[x; 0]` has none.)
        let (v, _) = self.expr_dest(op, (len > 0).then_some(p))?;
        if len == 0 {
            // `[x; 0]` takes `x` and holds none of it: it is dropped here (a constant is not: rustc's operand is the
            // constant itself, never materialized).
            if self.cx.needs_drop(et) && !self.is_const_path(op) {
                let vp = self.v_place(v, &etl);
                self.drop_value(vp, et)?;
            }
            return Ok(self.load_v(p, &tl));
        }
        self.store_v(p, v, &etl);
        if etl.size == 0 || len == 1 {
            return Ok(self.load_v(p, &tl));
        }
        // A byte element, or an integer zero, fills the rest with `memset` (`[0u8; 1 << 32]` takes a loop of four
        // billion copies otherwise).
        let zero_lit = self.nk(op) == k::E_LIT && etl.sc.is_some_and(|t| t <= TY_I128) && self.lit128(op) == Some(0);
        if len > 8 && (etl.size == 1 || zero_lit) {
            let base = self.addr_as(p, crate::coro_live::EV_PART);
            let byte = if etl.size == 1 { self.ld(p, TY_I8) } else { self.konst(TY_I8, 0) };
            let rest = self.b.slot(TY_PTR);
            self.b.imm(OP_ADDI, TY_I64, rest, base, etl.size);
            let n_ = self.konst(TY_I64, (len - 1) * etl.size as u64);
            self.emit_memset(rest, byte, n_);
        } else if len <= 8 {
            for i in 1..len as u32 {
                self.copy(p.at(i * etl.size), p, etl.size);
            }
        } else {
            // Doubling copies of what is filled so far (elements `[0, k)` to `[k, 2k)`, then `[0, 2k)` to `[2k, 4k)`,
            // ..): about log2(len) copies of sizes known here, where a loop copied one element per iteration (200M
            // steps of const evaluation for `[42u8; 32 << 20]`, tests/ui `mir/mir_heavy_promoted.rs`). (Filling the
            // elements: a write, not a borrow.)
            let base = self.addr_as(p, crate::coro_live::EV_PART);
            let from = crate::fx::Pl { b: crate::fx::Base::Ptr(base), off: 0, meta: None };
            let mut filled = 1u64;
            while filled < len {
                let k = filled.min(len - filled);
                self.copy(from.at((filled * etl.size as u64) as u32), from, (k * etl.size as u64) as u32);
                filled += k;
            }
        }
        Ok(self.load_v(p, &tl))
    }

    /// The place for the value of aggregate `n`: where `expr_dest` put it, else an object of its own.
    fn dest_or_obj(&mut self, n: u32, tl: &crate::ty::TL) -> crate::fx::Pl {
        match self.take_dest(n, tl.size) {
            Some(p) => p,
            None => self.obj(tl.size, tl.align),
        }
    }

    /// Whether `n` names a const item (possibly in parentheses).
    fn is_const_path(&self, n: u32) -> bool {
        match self.nk(n) {
            // A coerced constant (`[Y as X<dyn Tr>; 0]`) is a constant operand too (rustc 1.99, issue 143671).
            k::E_PAREN | k::E_CAST => self.is_const_path(self.kids(n)[0]),
            k::E_PATH => {
                let def = match self.tb.callee.get(&n) {
                    Some(&(d, _)) => d,
                    None => {
                        let r = self.tb.body.res[n as usize];
                        if res::class(r) != res::DEF {
                            return false;
                        }
                        res::payload(r)
                    }
                };
                matches!(self.cx.w.kind(def), dk::CONST | dk::ASSOC_CONST)
            }
            _ => false,
        }
    }

    pub fn struct_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let tl = self.tl(t)?;
        let kids = self.kids(n);
        let path = kids[0];
        let r = self.tb.body.res[path as usize];
        let def = match res::class(r) {
            res::DEF if matches!(self.cx.w.kind(res::payload(r)), dk::STRUCT | dk::VARIANT | dk::UNION) => {
                res::payload(r)
            }
            // A type-relative path (`Self::Variant { .. }`, `T::Assoc { .. }`): what the checker resolved it to.
            _ => match self.tb.callee.get(&path) {
                Some(c) => c.0,
                None => self.cx.ent(t)[1],
            },
        };
        let vi = self.cx.variant_of_def(def);
        let fields: &[u32] = self.cx.f.fields.get(&def).map_or(&[], Vec::as_slice);
        let ftys = self.field_tys(t, vi)?;
        let p = self.dest_or_obj(n, &tl);
        // `..base` is the last child; it may be a path itself (`S { a, ..s }`).
        let base = if self.fl(n) & k::F_HAS_BASE != 0 { kids.last().copied() } else { None };
        let has_default_rest = self.fl(n) & k::F_STRUCT_REST != 0 && base.is_none();
        let mut given = if has_default_rest || base.is_some() { vec![false; fields.len()] } else { Vec::new() };
        let mut init_arr = [(0u32, 0usize); 16];
        let mut init_len = 0usize;
        let mut init_vec = Vec::new();
        for &c in &kids[1..] {
            if Some(c) == base || self.nk(c) != k::E_FIELD_INIT {
                continue;
            }
            let fi = (self.tb.body)
                .field_pos(c, fields, |f| self.cx.w.defs[f as usize].name)
                .ok_or("unknown field in a struct literal")?;
            if !given.is_empty() {
                given[fi] = true;
            }
            if init_vec.is_empty() && init_len < init_arr.len() {
                init_arr[init_len] = (c, fi);
                init_len += 1;
            } else {
                if init_vec.is_empty() {
                    init_vec.reserve(kids.len());
                    init_vec.extend_from_slice(&init_arr[..init_len]);
                }
                init_vec.push((c, fi));
            }
        }
        let inits: &[(u32, usize)] = if init_vec.is_empty() { &init_arr[..init_len] } else { &init_vec };
        let omitted: Vec<usize> =
            if has_default_rest { (0..fields.len()).filter(|&fi| !given[fi]).collect() } else { Vec::new() };
        let mark = self.arg_ents.len();
        for (ii, &(c, fi)) in inits.iter().enumerate() {
            let fp = self.field_pl_raw(p, t, vi, fi)?;
            let (v, _) = self.expr_dest(c, Some(fp))?;
            let ftl = self.tl(ftys[fi])?;
            self.store_v(fp, v, &ftl);
            self.hold_part(fp, ftys[fi], omitted.is_empty() && ii + 1 == inits.len());
        }
        // `#![feature(default_field_values)]`: `S { a, .. }` evaluates each omitted field's `CONST_INIT` default.
        if !omitted.is_empty() {
            let targs = self.cx.targs(t);
            for (oi, &fi) in omitted.iter().enumerate() {
                let fdef = fields[fi];
                let fp = self.field_pl_raw(p, t, vi, fi)?;
                let ft = ftys[fi];
                let ftl = self.tl(ft)?;
                let key = crate::inst::Key::item(fdef, targs.clone());
                let v = match self.const_evaluated(key.clone(), ft)? {
                    Some(v) => v,
                    None => {
                        let f = self.cx.func_id(self.b.m, key);
                        self.emit_call(crate::call::Target::Direct(f), &[], ft)?
                    }
                };
                self.store_v(fp, v, &ftl);
                self.hold_part(fp, ft, oi + 1 == omitted.len());
            }
        }
        self.arg_ents.truncate(mark);
        // In a closure, a base it captured only field by field (`S { a, ..s }` captures `s.b`, edition 2021): each
        // field taken is its own capture (`s` itself is no place there: "unbound local").
        if let Some(b) = base
            && self.clo.is_some()
            && let Some((var, chain)) = self.chain_of_named(b)
            && !self.locals.contains_key(&var)
            && self.capture_place(var, &chain)?.is_none()
        {
            use concorde_check::capture_place::PK;
            for fi in (0..fields.len()).filter(|&fi| !given[fi]) {
                let mut projs = chain.clone();
                projs.push(PK::Field(fi as u32, 0));
                // (Or through a capture of a prefix: `S { b, ..v.c }` in a closure that assigns all of `v`.)
                let (fpl, _) =
                    self.capture_prefix(var, &projs)?.ok_or("a struct update's base field that is not captured")?;
                let ftl = self.tl(ftys[fi])?;
                let off = self.field_off(&tl, vi, fi)?;
                self.copy(p.at(off), fpl, ftl.size);
                if self.cx.needs_drop(ftys[fi]) {
                    self.note_cap_ent_move(var, &projs);
                }
            }
            self.set_variant(p, t, vi)?;
            return Ok(self.load_v(p, &tl));
        }
        if let Some(b) = base {
            // The base is not an extending context: a temporary base is the statement's.
            let ext = std::mem::replace(&mut self.extending, false);
            let r = self.place_adj(b);
            self.extending = ext;
            let (bp, _) = r?;
            let local = self.move_path(b);
            let mut whole = false;
            for fi in 0..fields.len() {
                if !given[fi] {
                    let ftl = self.tl(ftys[fi])?;
                    let off = self.field_off(&tl, vi, fi)?;
                    self.copy(p.at(off), bp.at(off), ftl.size);
                    if !self.cx.needs_drop(ftys[fi]) {
                        continue;
                    }
                    // The fields taken move out of the base, which keeps the others: a part of a local (its part
                    // flag), of a temporary (its drop leaves the field out), else the whole base is moved.
                    match &local {
                        Some((v, pre)) => {
                            let mut path = pre.clone();
                            path.push(fi as u32);
                            match self.part_flag(*v, &path) {
                                Some(f) => {
                                    let one = self.konst(TY_I8, 1);
                                    self.b.copy(TY_I8, f, one);
                                }
                                None => whole = true,
                            }
                        }
                        None if self.root_local(b).is_none() => self.note_temp_move(bp.at(off), ftl.size),
                        None => whole = true,
                    }
                }
            }
            if whole {
                self.note_move(b);
            }
        }
        self.set_variant(p, t, vi)?;
        Ok(self.load_v(p, &tl))
    }

    pub fn range_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        if self.cx.tkind(t) != tk::ADT {
            return Err("range type".into());
        }
        let tl = self.tl(t)?;
        let def = self.cx.ent(t)[1];
        let fields: &[u32] = self.cx.f.fields.get(&def).map_or(&[], Vec::as_slice);
        let ftys = self.field_tys(t, 0)?;
        let flags = self.fl(n);
        let kids = self.kids(n);
        let mut it = kids.into_iter();
        let lo = if flags & k::F_RANGE_LO != 0 { it.next() } else { None };
        let hi = if flags & k::F_RANGE_HI != 0 { it.next() } else { None };
        let p = self.obj(tl.size, tl.align);
        for (fi, &fd) in fields.iter().enumerate() {
            let src = match self.cx.name_str(fd) {
                "start" => lo,
                "end" => hi,
                _ => None,
            };
            let fp = self.field_pl(p, t, 0, fi)?;
            let ftl = self.tl(ftys[fi])?;
            match src {
                Some(c) => {
                    let (v, _) = self.expr_t(c)?;
                    self.store_v(fp, v, &ftl);
                }
                None => self.zero(fp, ftl.size),
            }
        }
        Ok(self.load_v(p, &tl))
    }

    /// The source text of the literal token of node `n`.
    pub fn lit_text(&self, n: u32) -> Option<String> {
        lit_text_of(self.cx, &self.tb, n)
    }

    pub fn lit128(&self, n: u32) -> Option<u128> {
        parse_int_lit128(&self.lit_text(n)?)
    }

    pub fn lit(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let body = &self.tb.body;
        let (class, val) = (body.lit[n as usize], body.litval[n as usize]);
        let tl = self.tl(t)?;
        match class {
            lit::INT | lit::CHAR | lit::BYTE | lit::BOOL => {
                let ty = tl.sc.ok_or("integer literal of a non-scalar type")?;
                // An integer-form literal of a float type (`1f16`, `3f128`, `366577337071337140000000000000000f64`):
                // parse from the source text so >`u64::MAX` values never saturate and `f16`/`f32`/`f128` round once.
                if class == lit::INT && self.is_f16(t) {
                    let b = self.lit_text(n).and_then(|s| crate::quad::float_bits(&s, 10, 5));
                    let b = b.map_or(crate::half::f16_bits(val as f64) as u64, |b| b as u64);
                    return Ok(V::Sc(self.konst_for(n, TY_I16, b), TY_I16));
                }
                if class == lit::INT && self.is_f128(t) {
                    let b = self
                        .lit_text(n)
                        .and_then(|s| crate::quad::float_bits(&s, 112, 15))
                        .or_else(|| {
                            let v = self.lit128(n).unwrap_or(val as u128);
                            crate::quad::float_bits(&v.to_string(), 112, 15)
                        })
                        .ok_or("f128 literal")?;
                    return Ok(V::Sc(self.konst128(b), TY_I128));
                }
                if ty == TY_F32 || ty == TY_F64 {
                    let f = val as f64;
                    let bits = if ty == TY_F32 {
                        lit_f32_bits(self.cx, &self.tb, n, f)
                    } else {
                        lit_f64_bits(self.cx, &self.tb, n, f)
                    };
                    return Ok(V::Sc(self.konst_for(n, ty, bits), ty));
                }
                if ty == TY_I128 && class == lit::INT {
                    // The flat body keeps 64 bits of a literal: read a 128-bit one again from its token.
                    let v = self.lit128(n).unwrap_or(val as u128);
                    return Ok(V::Sc(self.konst128(v), ty));
                }
                Ok(V::Sc(self.konst_for(n, ty, val), ty))
            }
            lit::FLOAT => {
                let ty = tl.sc.ok_or("float literal type")?;
                let f = f64::from_bits(val);
                // `f16` and `f128` from the literal's text (the flat body keeps an `f64`, which would round twice or
                // lose digits).
                if self.is_f16(t) {
                    let b = self.lit_text(n).and_then(|s| crate::quad::float_bits(&s, 10, 5));
                    let b = b.map_or(crate::half::f16_bits(f), |b| b as u16);
                    return Ok(V::Sc(self.konst_for(n, TY_I16, b as u64), TY_I16));
                }
                if self.is_f128(t) {
                    let b = self.lit_text(n).and_then(|s| crate::quad::float_bits(&s, 112, 15));
                    let b = b.ok_or("f128 literal")?;
                    return Ok(V::Sc(self.konst128(b), TY_I128));
                }
                let bits = if ty == TY_F32 { lit_f32_bits(self.cx, &self.tb, n, f) } else { f.to_bits() };
                Ok(V::Sc(self.konst_for(n, ty, bits), ty))
            }
            lit::STR | lit::BYTESTR | lit::CSTR => {
                let (off, len) = ((val >> 32) as usize, (val & 0xFFFF_FFFF) as usize);
                let mut bytes = self.tb.body.lits[off..off + len].to_vec();
                if class == lit::CSTR {
                    bytes.push(0);
                }
                let ro = self.cx.rodata(self.b.m, &bytes);
                let p = self.tmp(TY_PTR);
                self.b.global_addr(p, true, ro);
                if class == lit::BYTESTR {
                    Ok(V::Sc(p, TY_PTR))
                } else {
                    let l = self.konst(TY_I64, bytes.len() as u64);
                    Ok(self.fat_v(p, l))
                }
            }
            c => Err(format!("literal class {c}")),
        }
    }
}

#[cfg(test)]
mod tests {
    /// std's parse of an `f32` literal's text equals `quad::float_bits`' exact rounding.
    #[test]
    fn f32_text_bits_equal_float_bits() {
        let mut texts: Vec<String> = [
            "0.0",
            "1.0",
            "0.1",
            "1e10",
            "1E-10",
            "3.4028235e38",
            "3.4028236e38",
            "1.17549435e-38",
            "1.4e-45",
            "7e-46",
            "9007199791611905.0",
            "16777217.0",
            "16777216.5",
            "0.30000001192092896",
            "1_000.000_1",
            "2.5f32",
            "123456789012345678901234567890.0",
            "1.00000005960464477539062500001",
            "1.000000059604644775390625",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        for _ in 0..20000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let m = x % 100_000_000_000;
            let e = (x >> 40) % 90;
            texts.push(format!("{m}.{}e{}", x % 1000, e as i64 - 45));
            texts.push(format!("{}.{}", m / 1000, m % 1000));
        }
        for t in &texts {
            assert_eq!(super::f32_text_bits(t), crate::quad::float_bits(t, 23, 8), "{t}");
        }
    }

    #[test]
    fn large_integer_form_float_literals_parse_without_u64_saturation() {
        let big64 = "366577337071337140000000000000000f64";
        assert_eq!(super::f64_text_bits(big64), Some(366577337071337140000000000000000f64.to_bits()));
        let big32 = "366577337071337140000000000000000f32";
        assert_eq!(super::f32_text_bits(big32), Some(366577337071337140000000000000000f32.to_bits() as u128));
        assert_eq!(super::f64_text_bits("1_000_000_000_000_000_000_000f64"), Some(1e21_f64.to_bits()));
    }
}
