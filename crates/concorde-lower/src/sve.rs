//! SVE values in the generic intrinsics (`core::intrinsics::simd`): tuples of vectors (`sve_tuple_create2..4`,
//! `sve_tuple_get`, `sve_tuple_set`), `simd_cast`/`simd_as` between vectors with the same lanes per 128 bits (an
//! extension inside each lane's container; narrowing keeps the low bits a truncating store reads, so it is a copy), and
//! `simd_select`. A value is the register's bytes at the largest vector length (`scalable_type`), so tuples are copies
//! of 256-byte parts and the rest runs on z/p registers with machine instructions (`IR.md`, "Machine instructions").

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_layout::tycx::Kind;

const ZBYTES: u32 = 256;
/// `ptrue p7.<T>` (`T` in bits 22-23).
const PTRUE_P7: u32 = 0x2518_E3E7;
/// `sxtb z0.<T>, p7/m, z0.<T>`; `uxtb` +0x1_0000, `sxth` +0x2_0000, `uxth` +0x3_0000, `sxtw` +0x4_0000, `uxtw`
/// +0x5_0000.
const SXTB_Z0: u32 = 0x0410_BC00;
/// `sel z0.<T>, p0, z1.<T>, z2.<T>` and `sel p0.b, p0, p1.b, p2.b`.
const SEL_Z0: u32 = 0x0522_C020;
const SEL_P0: u32 = 0x2502_4230;

/// What a scalable type is: a vector of `lanes` per 128 bits of `elem`, a predicate, or a tuple.
#[derive(Clone, Copy, PartialEq)]
enum Sv {
    Vec { elem: u32, lanes: u8 },
    Pred,
    Tuple,
}

impl Fx<'_, '_, '_> {
    fn sv(&mut self, t: u32) -> Option<Sv> {
        let Kind::Adt(a) = self.cx.kind_of(t) else { return None };
        if !a.repr.scalable {
            return None;
        }
        match a.variants[0].as_slice() {
            [e] if a.repr.scalable_lanes != 0 => {
                if matches!(self.cx.kind_of(*e), Kind::Bool) {
                    Some(Sv::Pred)
                } else {
                    Some(Sv::Vec { elem: *e, lanes: a.repr.scalable_lanes })
                }
            }
            _ => Some(Sv::Tuple),
        }
    }

    /// `name` (after `core::intrinsics::`) when it is one of the module docs' on scalable types; `None` otherwise.
    pub fn sve_intrinsic(&mut self, name: &str, targs: &[u32], vals: &[(V, u32)], ret: u32) -> R<Option<V>> {
        if let Some(op) = name.strip_prefix("simd::scalable::") {
            let rtl = self.tl(ret)?;
            let out = self.obj(rtl.size, rtl.align);
            match op {
                "sve_tuple_create2" | "sve_tuple_create3" | "sve_tuple_create4" => {
                    for (i, &(v, t)) in vals.iter().enumerate() {
                        let tl = self.tl(t)?;
                        let src = self.v_place(v, &tl);
                        self.copy(out.at(i as u32 * ZBYTES), src, ZBYTES);
                    }
                }
                "sve_tuple_get" | "sve_tuple_set" => {
                    let idx = self.const_arg(*targs.get(2).ok_or("sve tuple index")?)?;
                    let (v, t) = vals[0];
                    let tl = self.tl(t)?;
                    let tup = self.v_place(v, &tl);
                    if op == "sve_tuple_get" {
                        self.copy(out, tup.at(idx * ZBYTES), ZBYTES);
                    } else {
                        self.copy(out, tup, tl.size);
                        let (x, xt) = vals[1];
                        let xtl = self.tl(xt)?;
                        let xp = self.v_place(x, &xtl);
                        self.copy(out.at(idx * ZBYTES), xp, ZBYTES);
                    }
                }
                _ => return Err(format!("intrinsic `{name}` is not supported yet")),
            }
            return Ok(Some(self.load_v(out, &rtl)));
        }
        let Some(op) = name.strip_prefix("simd::") else { return Ok(None) };
        let Some(&(_, t0)) = vals.first() else { return Ok(None) };
        match op {
            "simd_cast" | "simd_as" => {
                let (Some(Sv::Vec { elem: se, lanes }), Some(Sv::Vec { elem: te, lanes: tl_ })) =
                    (self.sv(t0), self.sv(ret))
                else {
                    return Ok(None);
                };
                if lanes != tl_ {
                    return Err(format!("simd_cast between scalable vectors of {lanes} and {tl_} lanes"));
                }
                let (ssz, tsz) = (self.tl(se)?.size, self.tl(te)?.size);
                let signed = self.cx.tint(se).is_some_and(|x| x.1);
                let rtl = self.tl(ret)?;
                let out = self.obj(rtl.size, rtl.align);
                let stl = self.tl(t0)?;
                let src = self.v_place(vals[0].0, &stl);
                if tsz <= ssz {
                    self.copy(out, src, ZBYTES);
                    return Ok(Some(self.load_v(out, &rtl)));
                }
                // Containers of 128 / lanes bits: `T` is their size; the extension is by the source element's.
                let csize = match 16 / lanes as u32 {
                    2 => 1,
                    4 => 2,
                    8 => 3,
                    _ => return Err(format!("simd_cast widening into {}-bit containers", 128 / lanes as u32)),
                };
                let from = match ssz {
                    1 => 0,
                    2 => 2,
                    4 => 4,
                    _ => return Err("simd_cast widening from 64-bit lanes".into()),
                } + !signed as u32;
                let (a, o) = (self.addr(src), self.addr(out));
                self.b.zld(false, 0, a, 0);
                self.b.insn(PTRUE_P7 | csize << 22);
                self.b.insn(SXTB_Z0 | csize << 22 | from << 16);
                self.b.zst(false, 0, o, 0);
                Ok(Some(self.load_v(out, &rtl)))
            }
            "simd_select" => {
                let (yt, kind) = (vals[1].1, self.sv(vals[1].1));
                let Some(kind) = kind else { return Ok(None) };
                let rtl = self.tl(ret)?;
                let out = self.obj(rtl.size, rtl.align);
                let mtl = self.tl(t0)?;
                let ytl = self.tl(yt)?;
                let m = self.v_place(vals[0].0, &mtl);
                let (y, n) = (self.v_place(vals[1].0, &ytl), self.v_place(vals[2].0, &ytl));
                let (ma, ya, na, o) = (self.addr(m), self.addr(y), self.addr(n), self.addr(out));
                self.b.zld(true, 0, ma, 0);
                match kind {
                    Sv::Pred => {
                        self.b.zld(true, 1, ya, 0);
                        self.b.zld(true, 2, na, 0);
                        self.b.insn(SEL_P0);
                        self.b.zst(true, 0, o, 0);
                    }
                    Sv::Vec { lanes, .. } => {
                        let csize = match 16 / lanes as u32 {
                            1 => 0,
                            2 => 1,
                            4 => 2,
                            _ => 3,
                        };
                        self.b.zld(false, 1, ya, 0);
                        self.b.zld(false, 2, na, 0);
                        self.b.insn(SEL_Z0 | csize << 22);
                        self.b.zst(false, 0, o, 0);
                    }
                    Sv::Tuple => return Err("simd_select of an SVE tuple".into()),
                }
                Ok(Some(self.load_v(out, &rtl)))
            }
            _ if self.sv(t0).is_some() || self.sv(ret).is_some() => {
                Err(format!("simd intrinsic `{op}` on scalable vectors is not supported yet"))
            }
            _ => Ok(None),
        }
    }

    /// The value of a const generic argument (`[VALUE, ty, lo, hi]`).
    pub fn const_arg(&mut self, c: u32) -> R<u32> {
        let c = self.cx.mono(c, &[])?;
        if c & concorde_ty::consts::CONST_TAG == 0 {
            return Err("a type where a const argument was expected".into());
        }
        let l = self.cx.list(c & !concorde_ty::consts::CONST_TAG);
        match l.as_slice() {
            [concorde_ty::consts::ck::VALUE, _, lo, ..] => Ok(*lo),
            _ => Err(format!("const argument {l:?} is not a value")),
        }
    }
}
