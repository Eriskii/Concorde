//! Writing a plan: the tokens of its ops, appended to a `Toks` or written into a destination that several threads
//! fill at once.

use super::*;

/// Appends the plan's tokens to `t` (the invocation's tokens and the definition are read from the same buffer).
pub fn write_plan(plan: &PlanOut, t: &mut Toks) {
    let n = plan.n_tok as usize;
    if n == 0 {
        return;
    }
    let base = t.len();
    let (src, cols) = Cols::spare_with_src(t, n);
    // SAFETY: `cols` owns `base..base + n` (reserved spare capacity) and `src` reads only `0..base` from the same
    // raw-pointer provenance (no `&Toks` reborrow while `Cols` is live).
    unsafe {
        write_plan_raw(&plan.ops, src, &cols, 0);
        t.set_len(base + n);
    }
}

/// Read-only raw column pointers into a `Toks` buffer (`0..len`). Constructed alongside `Cols` via
/// `Cols::spare_with_src` when reading `0..base` and writing `base..base + n` of the same `Toks`, avoiding Stacked
/// Borrows / LLVM `noalias` overlap between `&Toks` (`&[T]`) and `Cols` (`&mut [T]`).
#[derive(Clone, Copy)]
pub struct SrcCols {
    pub kind: *const u8,
    pub flags: *const u8,
    pub lo_prefix: *const u32,
    pub lo_tail: *const u32,
    pub hi_prefix: *const u32,
    pub hi_tail: *const u32,
    pub prefix_len: usize,
    pub aux: *const u32,
    pub ctx: *const u32,
    pub len: usize,
}
// SAFETY: read-only raw pointers into a `Toks` buffer whose `0..len` prefix is immutable while `SrcCols` is live.
unsafe impl Send for SrcCols {}
unsafe impl Sync for SrcCols {}

/// Copies `c` `u32`s from a split `(prefix[0..prefix_len], tail[0..])` logical array starting at `s` into `dst`.
#[inline(always)]
unsafe fn copy_split_u32(prefix: *const u32, tail: *const u32, prefix_len: usize, s: usize, dst: *mut u32, c: usize) {
    // SAFETY: caller guarantees `s + c <= logical len`, `dst[0..c]` writable and disjoint from `prefix`/`tail`.
    unsafe {
        if s >= prefix_len {
            std::ptr::copy_nonoverlapping(tail.add(s - prefix_len), dst, c);
        } else if s + c <= prefix_len {
            std::ptr::copy_nonoverlapping(prefix.add(s), dst, c);
        } else {
            let first = prefix_len - s;
            std::ptr::copy_nonoverlapping(prefix.add(s), dst, first);
            std::ptr::copy_nonoverlapping(tail, dst.add(first), c - first);
        }
    }
}

#[inline(always)]
unsafe fn read_split_u32(prefix: *const u32, tail: *const u32, prefix_len: usize, idx: usize) -> u32 {
    // SAFETY: caller guarantees `idx < logical len`.
    unsafe { if idx < prefix_len { *prefix.add(idx) } else { *tail.add(idx - prefix_len) } }
}

impl SrcCols {
    pub fn of(t: &Toks) -> SrcCols {
        let (lo_prefix, lo_tail, lp) = t.lo.raw_ptrs();
        let (hi_prefix, hi_tail, hp) = t.hi.raw_ptrs();
        debug_assert_eq!(lp, hp);
        SrcCols {
            kind: t.kind.as_ptr(),
            flags: t.flags.as_ptr(),
            lo_prefix,
            lo_tail,
            hi_prefix,
            hi_tail,
            prefix_len: lp,
            aux: t.aux.as_ptr(),
            ctx: t.ctx.as_ptr(),
            len: t.len(),
        }
    }

    /// Copies `c` tokens from `self[s..s + c]` into `dst[d..d + c]` across all six columns using
    /// `ptr::copy_nonoverlapping` (no `&[T]` or `&mut [T]` references over the backing allocation).
    ///
    /// # Safety
    /// `s + c <= self.len`, `d + c <= dst.kind.len()`, ranges are disjoint, and `dst[d..d + c]` is owned exclusively
    /// by this caller.
    #[inline]
    pub unsafe fn copy_to(&self, dst: &Cols, s: usize, d: usize, c: usize) {
        if c == 0 {
            return;
        }
        assert!(s + c <= self.len && d + c <= dst.kind.len());
        // SAFETY: bounds checked above; caller guarantees disjointness and exclusive ownership of `dst[d..d + c]`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.kind.add(s), dst.kind.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(self.flags.add(s), dst.flags.as_ptr().add(d), c);
            copy_split_u32(self.lo_prefix, self.lo_tail, self.prefix_len, s, dst.lo.as_ptr().add(d), c);
            copy_split_u32(self.hi_prefix, self.hi_tail, self.prefix_len, s, dst.hi.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(self.aux.add(s), dst.aux.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(self.ctx.add(s), dst.ctx.as_ptr().add(d), c);
        }
    }
}

/// The six token columns, as a destination several threads write at once (each its own range).
#[derive(Clone, Copy)]
pub struct Cols {
    pub kind: concorde_cpu::RawSlice<u8>,
    pub flags: concorde_cpu::RawSlice<u8>,
    pub lo: concorde_cpu::RawSlice<u32>,
    pub hi: concorde_cpu::RawSlice<u32>,
    pub aux: concorde_cpu::RawSlice<u32>,
    pub ctx: concorde_cpu::RawSlice<u32>,
}

impl Cols {
    /// The next `n` tokens of `t`'s spare capacity (reserved here), from index 0 at `t.len()`. Nothing may move or
    /// grow `t`'s columns until they are written and `Toks::set_len` is called.
    pub fn spare(t: &mut Toks, n: usize) -> Cols {
        Self::spare_with_src(t, n).1
    }

    /// Like `spare`, returning both read-only raw pointers to `0..base` (`SrcCols`) and writable raw pointers to
    /// `base..base + n` (`Cols`) derived from the same `as_mut_ptr()` borrow of each column.
    pub fn spare_with_src(t: &mut Toks, n: usize) -> (SrcCols, Cols) {
        let base = t.len();
        t.reserve(n);
        let lo_prefix_len = t.lo.prefix_len();
        debug_assert_eq!(lo_prefix_len, t.hi.prefix_len());
        let lo_prefix = t.lo.raw_ptrs().0;
        let hi_prefix = t.hi.raw_ptrs().0;
        let tail_base = base - lo_prefix_len;
        let (kp, fp, lp, hp, ap, cp) = (
            t.kind.as_mut_ptr(),
            t.flags.as_mut_ptr(),
            t.lo.tail_mut().as_mut_ptr(),
            t.hi.tail_mut().as_mut_ptr(),
            t.aux.as_mut_ptr(),
            t.ctx.as_mut_ptr(),
        );
        let src = SrcCols {
            kind: kp,
            flags: fp,
            lo_prefix,
            lo_tail: lp,
            hi_prefix,
            hi_tail: hp,
            prefix_len: lo_prefix_len,
            aux: ap,
            ctx: cp,
            len: base,
        };
        // SAFETY: `n` elements of every column were reserved past `base` (and `tail_base` for split `lo`/`hi`).
        let cols = unsafe {
            Cols {
                kind: concorde_cpu::RawSlice::new(kp.add(base), n),
                flags: concorde_cpu::RawSlice::new(fp.add(base), n),
                lo: concorde_cpu::RawSlice::new(lp.add(tail_base), n),
                hi: concorde_cpu::RawSlice::new(hp.add(tail_base), n),
                aux: concorde_cpu::RawSlice::new(ap.add(base), n),
                ctx: concorde_cpu::RawSlice::new(cp.add(base), n),
            }
        };
        (src, cols)
    }
}

/// Copies `c` tokens from `src[s..s + c]` into `dst[d..d + c]`, filling `ctx` with `fill_ctx` when `FILL_CTX` is
/// `true` or copying `src.ctx` otherwise, using only raw pointers (zero `&[T]`/`&mut [T]` aliasing over a shared
/// `Vec` allocation).
#[inline(always)]
unsafe fn copy_run<const FILL_CTX: bool>(src: SrcCols, s: usize, dst: &Cols, d: usize, c: usize, fill_ctx: u32) {
    if c == 0 {
        return;
    }
    assert!(s + c <= src.len && d + c <= dst.kind.len());
    // SAFETY: bounds checked above; caller guarantees disjoint ranges and exclusive ownership of `dst[d..d + c]`.
    unsafe {
        if c == 1 {
            *dst.kind.as_ptr().add(d) = *src.kind.add(s);
            *dst.flags.as_ptr().add(d) = *src.flags.add(s);
            *dst.lo.as_ptr().add(d) = read_split_u32(src.lo_prefix, src.lo_tail, src.prefix_len, s);
            *dst.hi.as_ptr().add(d) = read_split_u32(src.hi_prefix, src.hi_tail, src.prefix_len, s);
            *dst.aux.as_ptr().add(d) = *src.aux.add(s);
            *dst.ctx.as_ptr().add(d) = if FILL_CTX { fill_ctx } else { *src.ctx.add(s) };
        } else if c <= 8 {
            for k in 0..c {
                *dst.kind.as_ptr().add(d + k) = *src.kind.add(s + k);
                *dst.flags.as_ptr().add(d + k) = *src.flags.add(s + k);
                *dst.lo.as_ptr().add(d + k) = read_split_u32(src.lo_prefix, src.lo_tail, src.prefix_len, s + k);
                *dst.hi.as_ptr().add(d + k) = read_split_u32(src.hi_prefix, src.hi_tail, src.prefix_len, s + k);
                *dst.aux.as_ptr().add(d + k) = *src.aux.add(s + k);
                *dst.ctx.as_ptr().add(d + k) = if FILL_CTX { fill_ctx } else { *src.ctx.add(s + k) };
            }
        } else {
            std::ptr::copy_nonoverlapping(src.kind.add(s), dst.kind.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.flags.add(s), dst.flags.as_ptr().add(d), c);
            copy_split_u32(src.lo_prefix, src.lo_tail, src.prefix_len, s, dst.lo.as_ptr().add(d), c);
            copy_split_u32(src.hi_prefix, src.hi_tail, src.prefix_len, s, dst.hi.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.aux.add(s), dst.aux.as_ptr().add(d), c);
            if FILL_CTX {
                std::slice::from_raw_parts_mut(dst.ctx.as_ptr().add(d), c).fill(fill_ctx);
            } else {
                std::ptr::copy_nonoverlapping(src.ctx.add(s), dst.ctx.as_ptr().add(d), c);
            }
        }
    }
}

#[inline(always)]
fn synth_flags(w0: u32, is_last_op: bool) -> u8 {
    let mut fl = (w0 >> 16 & 255) as u8;
    if !(w0 & PF_CONT != 0 && !is_last_op) {
        fl &= !F_JOINT;
    }
    if w0 & PF_ALONE != 0 {
        fl |= F_ALONE;
    }
    fl
}

/// Marks elided expression-group boundaries (`PF_EXPR_OPEN`/`PF_EXPR_CLOSE`) and applies end-of-op `!PF_CONT`
/// (`& !F_JOINT`) and `PF_ALONE` (`| F_ALONE`) flag adjustments in one RMW.
#[inline]
unsafe fn finish_flags(flags: concorde_cpu::RawSlice<u8>, first: usize, last: usize, w0: u32, is_last_op: bool) {
    if w0 & PF_EXPR_OPEN != 0 {
        // SAFETY: caller just wrote nonempty `first..=last`.
        unsafe { *flags.as_ptr().add(first) |= F_EXPR_OPEN };
    }
    let cont = w0 & PF_CONT != 0 && !is_last_op;
    let alone = w0 & PF_ALONE != 0;
    let close = w0 & PF_EXPR_CLOSE != 0;
    if !cont || alone || close {
        // SAFETY: `last < flags.len()` was verified by the caller's write into `last`.
        unsafe {
            let p = flags.as_ptr().add(last);
            let mut fl = *p;
            if !cont {
                fl &= !F_JOINT;
            }
            if alone {
                fl |= F_ALONE;
            }
            if close {
                fl |= F_EXPR_CLOSE;
            }
            *p = fl;
        }
    }
}

/// Writes the tokens of `ops` into `dst` starting at token `at`, reading the invocation and the definition from
/// `src`. Same result as `write_plan`, for destinations that are not a growing `Toks`.
///
/// # Safety
/// No other thread touches `dst[at..at + plan tokens]`, and `src` is not written meanwhile.
pub unsafe fn write_plan_raw(ops: &[PlanOp], src: SrcCols, dst: &Cols, at: usize) {
    // SAFETY: the caller's contract.
    unsafe { write_plan_raw_in(ops, src, src, dst, at) }
}

#[inline(always)]
unsafe fn write_plan_impl(
    ops: &[PlanOp],
    def: SrcCols,
    args: SrcCols,
    dst: &Cols,
    at: usize,
    remap: impl Fn(u32) -> u32,
) {
    let last_idx = ops.len().saturating_sub(1);
    for (n, o) in ops.iter().enumerate() {
        let w0 = o[0];
        let op_ = w0 & 0xFF;
        let d = at + o[5] as usize;
        match op_ {
            P_COPY_DEF => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                // SAFETY: caller guarantees `def[s..s + c]` and `dst[d..d + c]` are in bounds and disjoint.
                unsafe {
                    copy_run::<true>(def, s, dst, d, c, remap(o[4]));
                    if c > 0 {
                        finish_flags(dst.flags, d, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                // SAFETY: caller guarantees `args[s..s + c]` and `dst[d..d + c]` are in bounds and disjoint.
                unsafe {
                    copy_run::<false>(args, s, dst, d, c, 0);
                    if c > 0 {
                        finish_flags(dst.flags, d, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            _ => {
                assert!(d < dst.kind.len());
                let fl = synth_flags(w0, n == last_idx);
                unsafe {
                    *dst.kind.as_ptr().add(d) = (w0 >> 8 & 255) as u8;
                    *dst.flags.as_ptr().add(d) = fl;
                    *dst.lo.as_ptr().add(d) = o[1];
                    *dst.hi.as_ptr().add(d) = o[2];
                    *dst.aux.as_ptr().add(d) = o[3];
                    *dst.ctx.as_ptr().add(d) = remap(o[4]);
                }
            }
        }
    }
}

/// Like `write_plan_raw`, shifting any synthesized context `>= old_base` by `new_base - old_base` on the fly so
/// rebasing runs in parallel with writing rather than mutating `PlanOut::ops` serially on the commit thread.
///
/// # Safety
/// No other thread touches `dst[at..at + plan tokens]`, and `src` is not written meanwhile.
pub unsafe fn write_plan_raw_rebased(
    ops: &[PlanOp],
    src: SrcCols,
    dst: &Cols,
    at: usize,
    old_base: u32,
    new_base: u32,
) {
    if old_base == new_base {
        // SAFETY: the caller's contract.
        unsafe { write_plan_raw_in(ops, src, src, dst, at) };
        return;
    }
    let delta = new_base.wrapping_sub(old_base);
    // SAFETY: the caller's contract.
    unsafe { write_plan_impl(ops, src, src, dst, at, |c| if c >= old_base { c.wrapping_add(delta) } else { c }) };
}

/// `write_plan_raw` for a plan made with `plan_entry_in`: definition tokens from `def`, argument tokens from `args`.
///
/// # Safety
/// As `write_plan_raw`, for both sources.
pub unsafe fn write_plan_raw_in(ops: &[PlanOp], def: SrcCols, args: SrcCols, dst: &Cols, at: usize) {
    // SAFETY: the caller's contract.
    unsafe { write_plan_impl(ops, def, args, dst, at, |c| c) };
}

/// Like `write_plan_raw`, but writes only the `kind`, `flags`, and `aux` columns (for GPU fragment parsing of deferred
/// bodies, which never reads `lo`, `hi`, or `ctx`).
///
/// # Safety
/// No other thread touches `kind`/`flags`/`aux` at `at..at + plan tokens`, and `src` is not written meanwhile.
pub unsafe fn write_plan_raw_kfa(
    ops: &[PlanOp],
    src: &Toks,
    kind: concorde_cpu::RawSlice<u8>,
    flags: concorde_cpu::RawSlice<u8>,
    aux: concorde_cpu::RawSlice<u32>,
    at: usize,
) {
    let last_idx = ops.len().saturating_sub(1);
    for (n, o) in ops.iter().enumerate() {
        let w0 = o[0];
        let op_ = w0 & 0xFF;
        let d = at + o[5] as usize;
        match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                unsafe {
                    if c == 1 {
                        assert!(d < kind.len());
                        *kind.as_ptr().add(d) = src.kind[s];
                        *flags.as_ptr().add(d) = src.flags[s];
                        *aux.as_ptr().add(d) = src.aux[s];
                    } else if c <= 8 {
                        assert!(d + c <= kind.len() && s + c <= src.len());
                        for k in 0..c {
                            *kind.as_ptr().add(d + k) = src.kind[s + k];
                            *flags.as_ptr().add(d + k) = src.flags[s + k];
                            *aux.as_ptr().add(d + k) = src.aux[s + k];
                        }
                    } else {
                        kind.slice_mut(d, d + c).copy_from_slice(&src.kind[s..s + c]);
                        flags.slice_mut(d, d + c).copy_from_slice(&src.flags[s..s + c]);
                        aux.slice_mut(d, d + c).copy_from_slice(&src.aux[s..s + c]);
                    }
                    if c > 0 {
                        finish_flags(flags, d, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            _ => {
                assert!(d < kind.len());
                let fl = synth_flags(w0, n == last_idx);
                unsafe {
                    *kind.as_ptr().add(d) = (w0 >> 8 & 255) as u8;
                    *flags.as_ptr().add(d) = fl;
                    *aux.as_ptr().add(d) = o[3];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave129_copy_run_def_and_arg_exact_across_lengths() {
        let mut t = Toks::default();
        for i in 0..32u32 {
            t.push(
                if i % 3 == 0 { kind::PUNCT } else { kind::IDENT },
                if i % 2 == 0 { F_JOINT } else { 0 },
                i * 10,
                i * 10 + 3,
                100 + i,
                700 + i,
            );
        }
        let base = t.len();
        let mut ops = Vec::new();
        let mut out_off = 0u32;
        for &(opc, s, c, ctx, flags_bits) in &[
            (P_COPY_DEF, 0u32, 0u32, 50u32, 0u32),
            (P_COPY_DEF, 1, 1, 51, PF_ALONE),
            (P_COPY_ARG, 2, 1, 99, PF_CONT),
            (P_COPY_DEF, 3, 4, 52, 0),
            (P_COPY_ARG, 7, 8, 99, PF_ALONE),
            (P_COPY_DEF, 10, 12, 53, PF_CONT),
            (P_COPY_ARG, 15, 13, 99, 0),
        ] {
            ops.push([opc | flags_bits, s, c, 0, ctx, out_off, 0, 0]);
            out_off += c;
        }
        let plan = PlanOut { status: PS_OK, n_tok: out_off, ops: ops.clone(), defers: vec![], stack: vec![] };
        write_plan(&plan, &mut t);
        assert_eq!(t.len(), base + out_off as usize);

        // Verify every written token's columns, context semantics (fill for DEF, preserve for ARG), and flag RMW.
        let mut pos = base;
        // (1) P_COPY_DEF len=1 ctx=51 PF_ALONE (not last)
        assert_eq!(t.aux[pos], 101);
        assert_eq!(t.ctx[pos], 51);
        assert_eq!(t.flags[pos] & F_ALONE, F_ALONE);
        assert_eq!(t.flags[pos] & F_JOINT, 0);
        pos += 1;
        // (2) P_COPY_ARG len=1 PF_CONT (keeps original ctx 702 & F_JOINT)
        assert_eq!(t.aux[pos], 102);
        assert_eq!(t.ctx[pos], 702);
        assert_eq!(t.flags[pos] & F_JOINT, F_JOINT);
        pos += 1;
        // (3) P_COPY_DEF len=4 ctx=52
        for k in 0..4usize {
            assert_eq!(t.aux[pos + k], 103 + k as u32);
            assert_eq!(t.ctx[pos + k], 52);
        }
        pos += 4;
        // (4) P_COPY_ARG len=8 PF_ALONE
        for k in 0..8usize {
            assert_eq!(t.aux[pos + k], 107 + k as u32);
            assert_eq!(t.ctx[pos + k], 707 + k as u32);
        }
        assert_eq!(t.flags[pos + 7] & F_ALONE, F_ALONE);
        pos += 8;
        // (5) P_COPY_DEF len=12 ctx=53 PF_CONT
        for k in 0..12usize {
            assert_eq!(t.aux[pos + k], 110 + k as u32);
            assert_eq!(t.ctx[pos + k], 53);
        }
        pos += 12;
        // (6) P_COPY_ARG len=13 (last op)
        for k in 0..13usize {
            assert_eq!(t.aux[pos + k], 115 + k as u32);
            assert_eq!(t.ctx[pos + k], 715 + k as u32);
        }
        assert_eq!(t.flags[pos + 12] & F_JOINT, 0);
        assert_eq!(pos + 13, t.len());
    }
}
