//! The operations of BMI, BMI2, SSE4.2's strings, AVX and AVX2 that `llvm.rs` and `llvm_x86.rs` do not have, in plain
//! code for any processor: `bextr`, `bzhi`, `pdep`, `pext`, `pcmpestr*`, `pcmpistr*`, `vtest*`, `vpermilvar`, the dot
//! product of 256 bits, and the gathers. And those of std's functions that are `asm!` there but need no instruction of
//! their own: the streaming stores and loads, and the bit tests.

use crate::R;
use crate::cx::Cx;
use crate::expr::V;
use crate::fx::{Base, Fx, Pl};
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;

/// How `pcmp?str*` compares, by its constant.
struct Strings {
    /// Of the elements: type, bytes, and whether they have a sign.
    ty: u8,
    bytes: u32,
    signed: bool,
    /// Elements in a vector.
    n: u32,
    imm: u32,
}

impl Cx<'_> {
    /// Whether `def` is one of std's x86-64 functions that `Fx::x86_asm_function` has the code of (or some other one of
    /// a similar name). Their bodies must not be inlined: the `asm!` is missing in them.
    pub(crate) fn x86_in_asm(&self, def: u32) -> bool {
        const NAMES: [&str; 10] = [
            "__cpuid_count",
            "__readeflags",
            "__writeeflags",
            "_bittest",
            "_mm_stream_",
            "_mm256_stream_",
            "_mm512_stream_",
            "_mm_mask_load_s",
            "_mm_maskz_load_s",
            "_mm_mask_store_s",
        ];
        let name = self.name_str(def);
        self.target.arch == concorde_load::Arch::X86_64
            && name.starts_with('_')
            && NAMES.iter().any(|n| name.starts_with(n))
            && self.path_str(def).starts_with("core::core_arch::x86")
    }
}

impl Fx<'_, '_, '_> {
    pub(crate) fn x86_rest_call(&mut self, link: &str, argn: &[u32], ret: u32) -> R<Option<V>> {
        if let Some(op) = link.strip_prefix("llvm.x86.bmi.") {
            return self.x86_bits(op, argn);
        }
        if let Some(op) = link.strip_prefix("llvm.x86.sse42.pcmp").and_then(|op| op.strip_suffix("128")) {
            return self.x86_strings(op, argn, ret);
        }
        if let Some(op) = link.strip_prefix("llvm.x86.avx2.gather.") {
            return self.x86_gather(op, argn, ret);
        }
        if let Some(op) = link.strip_prefix("llvm.x86.avx.vtest") {
            return self.x86_test_signs(op, argn);
        }
        match link {
            "llvm.x86.avx.vpermilvar.ps" | "llvm.x86.avx.vpermilvar.ps.256" => self.x86_permute(TY_I32, argn, ret),
            "llvm.x86.avx.vpermilvar.pd" | "llvm.x86.avx.vpermilvar.pd.256" => self.x86_permute(TY_I64, argn, ret),
            "llvm.x86.avx.dp.ps.256" => self.x86_dot(argn, ret),
            _ => Ok(None),
        }
    }

    /// The value of std's x86-64 function `def` if std writes it with `asm!` and plain code does the same (its parameters
    /// are at `pls`, of the types `pts`): the streaming stores and loads, which are aligned stores and loads that leave
    /// the cache alone, `_bittest` and its like, and `cpuid`, which knows of nothing. The others are an error. (The
    /// expander drops the `asm!` itself.)
    pub(crate) fn x86_asm_function(&mut self, def: u32, pls: &[Pl], pts: &[u32], ret: u32) -> R<Option<V>> {
        if !self.cx.x86_in_asm(def) {
            return Ok(None);
        }
        let name = self.cx.name_str(def);
        match name {
            // Truthful baseline x86-64 CPUID leaves (`M10`): leaf 0 reports `eax = 1` (max basic leaf = 1),
            // leaf 1 reports guaranteed x86-64 ISA features in `edx` (FPU/CMOV/MMX/FXSR/SSE/SSE2) plus enabled
            // target features in `ecx` (never claiming OSXSAVE/AVX since `xgetbv` returns 0); other leaves return 0.
            "__cpuid_count" => {
                let (out, rtl) = self.vec_out(ret)?;
                self.zero(out, rtl.size);
                if let Some(&leaf_pl) = pls.first()
                    && rtl.size >= 16
                {
                    let leaf = self.ld(leaf_pl, TY_I32);
                    let (k0, k1) = (self.konst(TY_I32, 0), self.konst(TY_I32, 1));
                    let (leaf1_ecx, leaf1_edx) = cpuid_leaf1_features(self.cx.target);
                    let (b_l0, b_chk1, b_l1, b_done) =
                        (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
                    self.b.jmp_cmp(OP_JMP_EQ, TY_I32, leaf, k0, b_l0);
                    self.goto(b_chk1);
                    self.b.place(b_l0);
                    self.st(out, TY_I32, k1);
                    self.goto(b_done);
                    self.b.place(b_chk1);
                    self.b.jmp_cmp(OP_JMP_EQ, TY_I32, leaf, k1, b_l1);
                    self.goto(b_done);
                    self.b.place(b_l1);
                    let (ecx_v, edx_v) = (self.konst(TY_I32, leaf1_ecx as u64), self.konst(TY_I32, leaf1_edx as u64));
                    self.st(out.at(8), TY_I32, ecx_v);
                    self.st(out.at(12), TY_I32, edx_v);
                    self.goto(b_done);
                    self.b.place(b_done);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "__readeflags" | "__writeeflags" | "_mm_mask_load_sh" | "_mm_maskz_load_sh" | "_mm_mask_store_sh"
            | "_mm_mask_load_ss" | "_mm_maskz_load_ss" | "_mm_mask_load_sd" | "_mm_maskz_load_sd"
            | "_mm_mask_store_ss" | "_mm_mask_store_sd" => {
                return Err(format!("the x86-64 `asm!` of `{name}` is not supported yet"));
            }
            _ => {}
        }
        let [first, second @ ..] = pls else { return Ok(None) };
        if let Some(rest) = name.strip_prefix("_bittest") {
            let (rest, ty, bits) = match rest.strip_suffix("64") {
                Some(rest) => (rest, TY_I64, 64),
                None => (rest, TY_I32, 32),
            };
            let change = match rest {
                "" => None,
                "andset" => Some(OP_OR),
                "andreset" => Some(OP_AND),
                "andcomplement" => Some(OP_XOR),
                _ => return Ok(None),
            };
            let (p, at) = (self.ld(*first, TY_PTR), self.ld(second[0], ty));
            return Ok(Some(self.x86_bit_test(change, ty, bits, p, at)));
        }
        let size = match name {
            "_mm_stream_ss" => 4,
            "_mm_stream_sd" => 8,
            "_mm_stream_ps"
            | "_mm_stream_pd"
            | "_mm_stream_si128"
            | "_mm_stream_si32"
            | "_mm_stream_si64"
            | "_mm256_stream_ps"
            | "_mm256_stream_pd"
            | "_mm256_stream_si256"
            | "_mm512_stream_ps"
            | "_mm512_stream_pd"
            | "_mm512_stream_si512" => self.tl(pts[1])?.size,
            "_mm_stream_load_si128" | "_mm256_stream_load_si256" | "_mm512_stream_load_si512" => {
                let p = self.ld(*first, TY_PTR);
                let (out, rtl) = self.vec_out(ret)?;
                self.copy(out, Pl { b: Base::Ptr(p), off: 0, meta: None }, rtl.size);
                return Ok(Some(self.load_v(out, &rtl)));
            }
            _ => return Ok(None),
        };
        let p = self.ld(*first, TY_PTR);
        self.copy(Pl { b: Base::Ptr(p), off: 0, meta: None }, second[0], size);
        Ok(Some(V::Zst))
    }

    /// `bt`, `bts`, `btr` and `btc` with memory: bit `at`, which has a sign, counted from the first bit of the number at
    /// `p`; so it may be in one of the numbers before or after that. `change` is what happens to the bit.
    fn x86_bit_test(&mut self, change: Option<u8>, ty: u8, bits: u64, p: Slot, at: Slot) -> V {
        let bytes = self.konst(TY_I64, bits / 8);
        let (low, by) = (self.konst(ty, bits - 1), self.konst(ty, u64::from(bits.trailing_zeros())));
        let (one, all) = (self.konst(ty, 1), self.konst(ty, u64::MAX >> (64 - bits)));
        let which = self.b.bin_new(OP_ASHR, ty, at, by);
        let which = self.int_conv(which, ty, TY_I64, true);
        let off = self.b.bin_new(OP_MUL, TY_I64, which, bytes);
        let q = self.b.bin_new(OP_ADD, TY_I64, p, off);
        let place = Pl { b: Base::Ptr(q), off: 0, meta: None };
        let bit = self.b.bin_new(OP_AND, ty, at, low);
        let old = self.ld(place, ty);
        if let Some(op) = change {
            let mask = self.b.bin_new(OP_SHL, ty, one, bit);
            let mask = if op == OP_AND { self.b.bin_new(OP_XOR, ty, mask, all) } else { mask };
            let new = self.b.bin_new(op, ty, old, mask);
            self.st(place, ty, new);
        }
        let shifted = self.b.bin_new(OP_LSHR, ty, old, bit);
        let r = self.b.bin_new(OP_AND, ty, shifted, one);
        V::Sc(self.int_conv(r, ty, TY_I8, false), TY_I8)
    }

    /// `yes()` where `a op b` holds, else `no`.
    fn choose(&mut self, op: u8, ty: u8, a: Slot, b: Slot, no: Slot, yes: impl FnOnce(&mut Self) -> Slot) -> Slot {
        let d = self.tmp(ty);
        let (holds, done) = (self.b.new_block(), self.b.new_block());
        self.b.jmp_cmp(op, ty, a, b, holds);
        self.b.copy(ty, d, no);
        self.goto(done);
        self.b.place(holds);
        let v = yes(self);
        self.b.copy(ty, d, v);
        self.goto(done);
        self.b.place(done);
        d
    }

    /// `body` for every number from `from` below `end`, both of type `TY_I32`.
    fn count(&mut self, from: Slot, end: Slot, body: impl FnOnce(&mut Self, Slot)) {
        let i = self.tmp(TY_I32);
        self.b.copy(TY_I32, i, from);
        let (head, inside, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
        self.enter(head);
        self.b.jmp_cmp(OP_JMP_ULT, TY_I32, i, end, inside);
        self.goto(done);
        self.b.place(inside);
        body(self, i);
        let one = self.konst(TY_I32, 1);
        self.b.bin(OP_ADD, TY_I32, i, i, one);
        self.goto(head);
        self.b.place(done);
    }

    /// The number of 16 bits for `f` in the direction `mode` (1 down, 2 up, 3 to zero), from the nearest one, `h`: that
    /// or its neighbour.
    pub(crate) fn half_toward(&mut self, mode: u32, f: Slot, h: Slot) -> Slot {
        if mode == 0 {
            return h;
        }
        let back = self.half_to(h, TY_F32);
        let (zero, one) = (self.konst(TY_I16, 0), self.konst(TY_I16, 1));
        // Bits count away from zero on either side.
        let (more, less) = (self.b.bin_new(OP_ADD, TY_I16, h, one), self.b.bin_new(OP_SUB, TY_I16, h, one));
        let float_zero = self.konst(TY_F32, 0);
        // `h` is on the wrong side: above `f` for down, below it for up. To zero is down above it and up below.
        let above = self.b.cmp_new(OP_FCMP_GT, TY_F32, back, f);
        let below = self.b.cmp_new(OP_FCMP_LT, TY_F32, back, f);
        let wrong = match mode {
            1 => above,
            2 => below,
            _ => {
                let positive = self.b.cmp_new(OP_FCMP_GT, TY_F32, f, float_zero);
                let negative = self.b.cmp_new(OP_FCMP_LT, TY_F32, f, float_zero);
                let p = self.b.bin_new(OP_AND, TY_I8, above, positive);
                let n = self.b.bin_new(OP_AND, TY_I8, below, negative);
                self.b.bin_new(OP_OR, TY_I8, p, n)
            }
        };
        let moved = match mode {
            1 => self.choose(OP_JMP_SLT, TY_I16, h, zero, less, |_| more),
            2 => self.choose(OP_JMP_SLT, TY_I16, h, zero, more, |_| less),
            _ => less,
        };
        let r = self.tmp(TY_I16);
        let done = self.b.new_block();
        self.b.copy(TY_I16, r, h);
        self.b.jmp_z(wrong, done);
        self.b.copy(TY_I16, r, moved);
        self.goto(done);
        self.b.place(done);
        r
    }

    /// `bextr`, `bzhi`, `pdep` and `pext` of 32 and 64 bits.
    fn x86_bits(&mut self, op: &str, argn: &[u32]) -> R<Option<V>> {
        let (name, ty, bits) = match op.split_once('.') {
            Some((name, "32")) => (name, TY_I32, 32),
            Some((name, "64")) => (name, TY_I64, 64),
            _ => return Ok(None),
        };
        let ((av, _), (bv, _)) = (self.expr_t(argn[0])?, self.expr_t(argn[1])?);
        let (a, b) = (self.sc(av, ty)?, self.sc(bv, ty)?);
        let (zero, one, all) = (self.konst(ty, 0), self.konst(ty, 1), self.konst(ty, bits));
        let byte = self.konst(ty, 0xFF);
        // The lowest `n` bits of `x`: all of them from `bits` on.
        let lowest = |s: &mut Self, x: Slot, n: Slot| {
            s.choose(OP_JMP_ULT, ty, n, all, x, |s| {
                let end = s.b.bin_new(OP_SHL, ty, one, n);
                let mask = s.b.bin_new(OP_SUB, ty, end, one);
                s.b.bin_new(OP_AND, ty, x, mask)
            })
        };
        let r = match name {
            "bzhi" => {
                let n = self.b.bin_new(OP_AND, ty, b, byte);
                lowest(self, a, n)
            }
            "bextr" => {
                let from = self.b.bin_new(OP_AND, ty, b, byte);
                let eight = self.konst(ty, 8);
                let upper = self.b.bin_new(OP_LSHR, ty, b, eight);
                let n = self.b.bin_new(OP_AND, ty, upper, byte);
                let x = self.choose(OP_JMP_ULT, ty, from, all, zero, |s| s.b.bin_new(OP_LSHR, ty, a, from));
                lowest(self, x, n)
            }
            // One round for each bit of the mask, from the lowest on.
            "pdep" | "pext" => {
                let (left, mask, r, at) = (self.tmp(ty), self.tmp(ty), self.tmp(ty), self.tmp(ty));
                for (d, s) in [(left, a), (mask, b), (r, zero), (at, one)] {
                    self.b.copy(ty, d, s);
                }
                let (head, inside, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.enter(head);
                self.b.jmp_cmp(OP_JMP_NE, ty, mask, zero, inside);
                self.goto(done);
                self.b.place(inside);
                let below = self.b.bin_new(OP_SUB, ty, mask, one);
                let rest = self.b.bin_new(OP_AND, ty, mask, below);
                let bit = self.b.bin_new(OP_XOR, ty, mask, rest);
                // (Taken from where in `a`, and put where.)
                let (from, to) = if name == "pdep" { (at, bit) } else { (bit, at) };
                let there = self.b.bin_new(OP_AND, ty, left, from);
                let new = self.choose(OP_JMP_NE, ty, there, zero, r, |s| s.b.bin_new(OP_OR, ty, r, to));
                self.b.copy(ty, r, new);
                self.b.bin(OP_ADD, ty, at, at, at);
                self.b.copy(ty, mask, rest);
                self.goto(head);
                self.b.place(done);
                r
            }
            _ => return Ok(None),
        };
        Ok(Some(V::Sc(r, ty)))
    }

    /// Element `i` (`TY_I32`) of the vector at `base` as `TY_I32`.
    fn string_element(&mut self, s: &Strings, base: Slot, i: Slot) -> Slot {
        let at = self.int_conv(i, TY_I32, TY_I64, false);
        let p = self.scaled_ptr(base, at, s.bytes);
        let at = self.deref_slot(p);
        self.ld_conv(at, s.ty, TY_I32, s.signed)
    }

    /// `pcmpestr*` (`e`: with lengths) and `pcmpistr*` (`i`: up to the first zero): the mask `m`, the index `i`, or
    /// one of the flags.
    fn x86_strings(&mut self, op: &str, argn: &[u32], ret: u32) -> R<Option<V>> {
        let (lengths, want) = match op.split_at_checked(4) {
            Some(("estr", want)) => (true, want),
            Some(("istr", want)) => (false, want),
            _ => return Ok(None),
        };
        let (a, _) = self.vec_arg(argn[0])?;
        let given = if lengths { Some(self.expr_t(argn[1])?.0) } else { None };
        let (b, _) = self.vec_arg(argn[if lengths { 2 } else { 1 }])?;
        let given = match given {
            Some(la) => Some((la, self.expr_t(argn[3])?.0)),
            None => None,
        };
        let imm = self.vec_imm_u32(argn[if lengths { 4 } else { 2 }])?;
        let words = imm & 1 != 0;
        let s = Strings {
            ty: if words { TY_I16 } else { TY_I8 },
            bytes: if words { 2 } else { 1 },
            signed: imm & 2 != 0,
            n: if words { 8 } else { 16 },
            imm,
        };
        let (zero, one, n) = (self.konst(TY_I32, 0), self.konst(TY_I32, 1), self.konst(TY_I32, s.n as u64));
        let (la, lb) = match given {
            // The size of the number, and no more than there are elements.
            Some((la, lb)) => {
                let mut length = |v: V| {
                    let v = self.sc(v, TY_I32)?;
                    let size = self.choose(OP_JMP_SLT, TY_I32, v, zero, v, |f| f.b.bin_new(OP_SUB, TY_I32, zero, v));
                    Ok::<_, String>(self.choose(OP_JMP_ULT, TY_I32, size, n, n, |_| size))
                };
                (length(la)?, length(lb)?)
            }
            None => {
                let mut length = |p: Pl| {
                    let mut len = n;
                    for i in (0..s.n).rev() {
                        let x = self.ld_conv(p.at(i * s.bytes), s.ty, TY_I32, false);
                        let here = self.konst(TY_I32, i as u64);
                        len = self.choose(OP_JMP_EQ, TY_I32, x, zero, len, |_| here);
                    }
                    len
                };
                (length(a), length(b))
            }
        };
        let (a, b) = (self.addr(a), self.addr(b));
        let found = self.string_matches(&s, a, la, b, lb);
        // Negated: all, or where `b` has an element.
        let turned = match imm >> 4 & 3 {
            1 => Some(n),
            3 => Some(lb),
            _ => None,
        };
        let found = match turned {
            Some(len) => {
                let end = self.b.bin_new(OP_SHL, TY_I32, one, len);
                let mask = self.b.bin_new(OP_SUB, TY_I32, end, one);
                self.b.bin_new(OP_XOR, TY_I32, found, mask)
            }
            None => found,
        };
        if want == "m" {
            return self.string_mask(&s, found, ret).map(Some);
        }
        let flag = |f: &mut Self, op: u8, x: Slot, y: Slot| {
            let bit = f.b.cmp_new(op, TY_I32, x, y);
            f.int_conv(bit, TY_I8, TY_I32, false)
        };
        let r = match want {
            // The lowest or the highest that is set, or the number of elements.
            "i" => self.choose(OP_JMP_NE, TY_I32, found, zero, n, |f| {
                let bit = if imm & 0x40 != 0 {
                    found
                } else {
                    let minus = f.b.bin_new(OP_SUB, TY_I32, zero, found);
                    f.b.bin_new(OP_AND, TY_I32, found, minus)
                };
                let above = f.tmp(TY_I32);
                f.b.op(OP_BITOP, TY_I32, 0, above, bit, 0);
                let last = f.konst(TY_I32, 31);
                f.b.bin_new(OP_SUB, TY_I32, last, above)
            }),
            "ic" => flag(self, OP_ICMP_NE, found, zero),
            "io" => self.b.bin_new(OP_AND, TY_I32, found, one),
            "iz" => flag(self, OP_ICMP_ULT, lb, n),
            "is" => flag(self, OP_ICMP_ULT, la, n),
            "ia" => {
                let (none, whole) = (flag(self, OP_ICMP_EQ, found, zero), flag(self, OP_ICMP_EQ, lb, n));
                self.b.bin_new(OP_AND, TY_I32, none, whole)
            }
            _ => return Ok(None),
        };
        Ok(Some(V::Sc(r, TY_I32)))
    }

    /// Bit `j` of the result (`TY_I32`): whether element `j` of `b`, or the string from there on, is what `a` asks for.
    fn string_matches(&mut self, s: &Strings, a: Slot, la: Slot, b: Slot, lb: Slot) -> Slot {
        let (zero, one, n) = (self.konst(TY_I32, 0), self.konst(TY_I32, 1), self.konst(TY_I32, s.n as u64));
        let found = self.tmp(TY_I32);
        self.b.copy(TY_I32, found, zero);
        let how = s.imm >> 2 & 3;
        self.count(zero, n, |f, j| {
            let hit = f.tmp(TY_I32);
            // (Strings are equal until an element says something else.)
            f.b.copy(TY_I32, hit, if how == 3 { one } else { zero });
            let (next, yes, no) = (f.b.new_block(), f.b.new_block(), f.b.new_block());
            match how {
                // Any element of `a`, or a pair of them that has it in between.
                0 | 1 => {
                    f.b.jmp_cmp(OP_JMP_ULE, TY_I32, lb, j, no);
                    let y = f.string_element(s, b, j);
                    let end = match how {
                        0 => la,
                        // (Pairs that are there with both.)
                        _ => f.b.bin_new(OP_LSHR, TY_I32, la, one),
                    };
                    f.count(zero, end, |f, i| {
                        if how == 0 {
                            let x = f.string_element(s, a, i);
                            f.b.jmp_cmp(OP_JMP_EQ, TY_I32, x, y, yes);
                        } else {
                            let skip = f.b.new_block();
                            let first = f.b.bin_new(OP_ADD, TY_I32, i, i);
                            let second = f.b.bin_new(OP_ADD, TY_I32, first, one);
                            let (x, z) = (f.string_element(s, a, first), f.string_element(s, a, second));
                            f.b.jmp_cmp(OP_JMP_SLT, TY_I32, y, x, skip);
                            f.b.jmp_cmp(OP_JMP_SLE, TY_I32, y, z, yes);
                            f.goto(skip);
                            f.b.place(skip);
                        }
                    });
                    f.goto(no);
                }
                // The element in the same place. Behind the end of both nothing is different.
                2 => {
                    let (in_a, both_out) = (f.b.new_block(), f.b.new_block());
                    f.b.jmp_cmp(OP_JMP_ULT, TY_I32, j, la, in_a);
                    f.b.jmp_cmp(OP_JMP_ULT, TY_I32, j, lb, no);
                    f.goto(both_out);
                    f.b.place(both_out);
                    f.goto(yes);
                    f.b.place(in_a);
                    f.b.jmp_cmp(OP_JMP_ULE, TY_I32, lb, j, no);
                    let (x, y) = (f.string_element(s, a, j), f.string_element(s, b, j));
                    f.b.jmp_cmp(OP_JMP_EQ, TY_I32, x, y, yes);
                    f.goto(no);
                }
                // All of `a` from here on, as far as the vector goes.
                _ => {
                    let left = f.b.bin_new(OP_SUB, TY_I32, n, j);
                    let end = f.choose(OP_JMP_ULT, TY_I32, la, left, left, |_| la);
                    let other = f.b.new_block();
                    f.count(zero, end, |f, i| {
                        let at = f.b.bin_new(OP_ADD, TY_I32, i, j);
                        f.b.jmp_cmp(OP_JMP_ULE, TY_I32, lb, at, other);
                        let (x, y) = (f.string_element(s, a, i), f.string_element(s, b, at));
                        f.b.jmp_cmp(OP_JMP_NE, TY_I32, x, y, other);
                    });
                    f.goto(yes);
                    f.b.place(other);
                    f.b.copy(TY_I32, hit, zero);
                    f.goto(no);
                }
            }
            f.b.place(yes);
            f.b.copy(TY_I32, hit, one);
            f.goto(next);
            f.b.place(no);
            f.b.copy(TY_I32, hit, zero);
            f.goto(next);
            f.b.place(next);
            let bit = f.b.bin_new(OP_SHL, TY_I32, hit, j);
            f.b.bin(OP_OR, TY_I32, found, found, bit);
        });
        found
    }

    /// The bits as a number in a vector, or as whole elements.
    fn string_mask(&mut self, s: &Strings, found: Slot, ret: u32) -> R<V> {
        let (out, rtl) = self.vec_out(ret)?;
        self.zero(out, rtl.size);
        if s.imm & 0x40 == 0 {
            self.st(out, TY_I32, found);
            return Ok(self.load_v(out, &rtl));
        }
        let (zero, one) = (self.konst(TY_I32, 0), self.konst(TY_I32, 1));
        for i in 0..s.n {
            let k = self.konst(TY_I32, i as u64);
            let down = self.b.bin_new(OP_LSHR, TY_I32, found, k);
            let bit = self.b.bin_new(OP_AND, TY_I32, down, one);
            let whole = self.b.bin_new(OP_SUB, TY_I32, zero, bit);
            let whole = self.int_conv(whole, TY_I32, s.ty, false);
            self.st(out.at(i * s.bytes), s.ty, whole);
        }
        Ok(self.load_v(out, &rtl))
    }

    /// Lanes read from memory where the mask's top bit is set, by indices of 32 (`d`) or 64 bits (`q`), as numbers of
    /// 32 (`d`, `ps`) or 64 (`q`, `pd`). The other lanes are those of the first argument, and 0 where there is no index.
    fn x86_gather(&mut self, op: &str, argn: &[u32], ret: u32) -> R<Option<V>> {
        let mut parts = op.split('.');
        let ity = if parts.next() == Some("d") { TY_I32 } else { TY_I64 };
        let ty = if matches!(parts.next(), Some("d" | "ps")) { TY_I32 } else { TY_I64 };
        let size = |ty: u8| if ty == TY_I32 { 4 } else { 8 };
        let (src, _) = self.vec_arg(argn[0])?;
        let base = self.expr_t(argn[1])?.0;
        let base = self.sc(base, TY_PTR)?;
        let (index, itl) = self.vec_arg(argn[2])?;
        let (mask, _) = self.vec_arg(argn[3])?;
        let scale = self.vec_imm_u32(argn[4])? & 0xFF;
        let (out, rtl) = self.vec_out(ret)?;
        let zero = self.konst(ty, 0);
        for i in 0..rtl.size / size(ty) {
            let at = i * size(ty);
            if i >= itl.size / size(ity) {
                self.st(out.at(at), ty, zero);
                continue;
            }
            let (keep, m) = (self.ld(src.at(at), ty), self.ld(mask.at(at), ty));
            let x = self.choose(OP_JMP_SLT, ty, m, zero, keep, |f| {
                let k = f.ld_conv(index.at(i * size(ity)), ity, TY_I64, true);
                let p = f.wrapping_ptr(base, k, scale);
                let there = f.deref_slot(p);
                f.ld(there, ty)
            });
            self.st(out.at(at), ty, x);
        }
        Ok(Some(self.load_v(out, &rtl)))
    }

    /// `vtestps`, `vtestpd`: what `ptest` says, of the lanes' top bits.
    fn x86_test_signs(&mut self, op: &str, argn: &[u32]) -> R<Option<V>> {
        let Some((flag, ty)) = op.split_once('.') else { return Ok(None) };
        let ((ap, atl), (bp, _)) = (self.vec_arg(argn[0])?, self.vec_arg(argn[1])?);
        let (ty, size) = if ty.starts_with("ps") { (TY_I32, 4) } else { (TY_I64, 8) };
        let (zero, all) = (self.konst(ty, 0), self.konst(ty, u64::MAX >> (64 - 8 * size)));
        let (mut inside, mut outside) = (zero, zero);
        for at in (0..atl.size).step_by(size) {
            let (x, y) = (self.ld(ap.at(at), ty), self.ld(bp.at(at), ty));
            let both = self.b.bin_new(OP_AND, ty, x, y);
            inside = self.b.bin_new(OP_OR, ty, inside, both);
            let not = self.b.bin_new(OP_XOR, ty, x, all);
            let rest = self.b.bin_new(OP_AND, ty, not, y);
            outside = self.b.bin_new(OP_OR, ty, outside, rest);
        }
        let mut signs = |v: Slot, set: bool| {
            // (Below zero: the top bit is set.)
            let set_bit = self.b.cmp_new(OP_ICMP_SLT, ty, v, zero);
            let one = self.konst(TY_I8, 1);
            if set { set_bit } else { self.b.bin_new(OP_XOR, TY_I8, set_bit, one) }
        };
        let bit = match flag {
            "z" => signs(inside, false),
            "c" => signs(outside, false),
            "nzc" => {
                let (x, y) = (signs(inside, true), signs(outside, true));
                self.b.bin_new(OP_AND, TY_I8, x, y)
            }
            _ => return Ok(None),
        };
        Ok(Some(V::Sc(self.int_conv(bit, TY_I8, TY_I32, false), TY_I32)))
    }

    /// `vpermilps`, `vpermilpd` with a vector of indices: lanes of the same 16 bytes.
    fn x86_permute(&mut self, ty: u8, argn: &[u32], ret: u32) -> R<Option<V>> {
        let (ap, bp, out, rtl) = self.vec_args2_out(argn, ret)?;
        let size = if ty == TY_I32 { 4 } else { 8 };
        let a = self.addr(ap);
        for at in (0..rtl.size).step_by(size as usize) {
            let i = self.ld_conv(bp.at(at), ty, TY_I64, false);
            // (Of 64 bits the second bit counts.)
            let i = if ty == TY_I32 {
                i
            } else {
                let one = self.konst(TY_I64, 1);
                self.b.bin_new(OP_LSHR, TY_I64, i, one)
            };
            let last = self.konst(TY_I64, 16 / size as u64 - 1);
            let i = self.b.bin_new(OP_AND, TY_I64, i, last);
            let p = self.scaled_ptr(a, i, size);
            let there = self.deref_slot(p).at(at / 16 * 16);
            let x = self.ld(there, ty);
            self.st(out.at(at), ty, x);
        }
        Ok(Some(self.load_v(out, &rtl)))
    }

    /// `vdpps` of 256 bits: the dot product of each half by itself.
    fn x86_dot(&mut self, argn: &[u32], ret: u32) -> R<Option<V>> {
        let (ap, bp, out, rtl) = self.vec_args2_out(argn, ret)?;
        let imm = self.vec_imm_u32(argn[2])?;
        let zero = self.konst(TY_F32, 0);
        for half in (0..rtl.size).step_by(16) {
            let p: [Slot; 4] = std::array::from_fn(|i| {
                if imm >> (4 + i) & 1 == 0 {
                    return zero;
                }
                let at = half + 4 * i as u32;
                let (x, y) = (self.ld(ap.at(at), TY_F32), self.ld(bp.at(at), TY_F32));
                self.b.bin_new(OP_FMUL, TY_F32, x, y)
            });
            let (lo, hi) = (self.b.bin_new(OP_FADD, TY_F32, p[0], p[1]), self.b.bin_new(OP_FADD, TY_F32, p[2], p[3]));
            let sum = self.b.bin_new(OP_FADD, TY_F32, lo, hi);
            for i in 0..4 {
                self.st(out.at(half + 4 * i), TY_F32, if imm >> i & 1 != 0 { sum } else { zero });
            }
        }
        Ok(Some(self.load_v(out, &rtl)))
    }
}

/// Leaf-1 `(ecx, edx)` CPUID feature bitmasks truthfully reflecting `target`'s guaranteed x86-64 ISA (`M10`).
pub(crate) fn cpuid_leaf1_features(target: concorde_load::TargetSpec) -> (u32, u32) {
    // Baseline x86-64 ABI guarantees FPU (0), CMOV (15), MMX (23), FXSR (24), SSE (25), SSE2 (26).
    let mut edx: u32 = (1 << 0) | (1 << 15) | (1 << 23) | (1 << 24) | (1 << 25) | (1 << 26);
    let mut ecx: u32 = 0;
    for &entry in target.target_cfg() {
        let Some(feat) = entry.strip_prefix("target_feature=") else { continue };
        match feat {
            "fxsr" => edx |= 1 << 24,
            "sse" => edx |= 1 << 25,
            "sse2" => edx |= 1 << 26,
            "sse3" => ecx |= 1 << 0,
            "pclmulqdq" => ecx |= 1 << 1,
            "ssse3" => ecx |= 1 << 9,
            "fma" => ecx |= 1 << 12,
            "cmpxchg16b" => ecx |= 1 << 13,
            "sse4.1" => ecx |= 1 << 19,
            "sse4.2" => ecx |= 1 << 20,
            "movbe" => ecx |= 1 << 22,
            "popcnt" => ecx |= 1 << 23,
            "aes" => ecx |= 1 << 25,
            "f16c" => ecx |= 1 << 29,
            "rdrand" => ecx |= 1 << 30,
            _ => {}
        }
    }
    (ecx, edx)
}

#[cfg(test)]
mod tests {
    use super::cpuid_leaf1_features;
    use concorde_load::TargetSpec;

    #[test]
    fn wave97_cpuid_leaf1_reports_truthful_x86_64_baseline_and_target_features() {
        let (lin_ecx, lin_edx) = cpuid_leaf1_features(TargetSpec::X86_64_UNKNOWN_LINUX_GNU);
        // Baseline SSE (bit 25) and SSE2 (bit 26) must always be reported on x86-64.
        assert_ne!(lin_edx & (1 << 25), 0, "SSE bit must be set");
        assert_ne!(lin_edx & (1 << 26), 0, "SSE2 bit must be set");
        assert_eq!(lin_ecx, 0, "baseline Linux x86-64 must not falsely advertise SSE3/SSE4.1/AVX");

        let (mac_ecx, mac_edx) = cpuid_leaf1_features(TargetSpec::X86_64_APPLE_DARWIN);
        assert_ne!(mac_edx & (1 << 25), 0);
        assert_ne!(mac_edx & (1 << 26), 0);
        // macOS x86-64 target enables SSE3 (0), SSSE3 (9), CMPXCHG16B (13), SSE4.1 (19), and NOT AVX/OSXSAVE (27/28).
        assert_eq!(mac_ecx, (1 << 0) | (1 << 9) | (1 << 13) | (1 << 19));
        assert_eq!(mac_ecx & ((1 << 27) | (1 << 28)), 0, "must not claim OSXSAVE/AVX when xgetbv returns 0");
    }
}
