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
    pub lo: *const u32,
    pub hi: *const u32,
    pub aux: *const u32,
    pub ctx: *const u32,
    pub len: usize,
}
// SAFETY: read-only raw pointers into a `Toks` buffer whose `0..len` prefix is immutable while `SrcCols` is live.
unsafe impl Send for SrcCols {}
unsafe impl Sync for SrcCols {}

impl SrcCols {
    pub fn of(t: &Toks) -> SrcCols {
        SrcCols {
            kind: t.kind.as_ptr(),
            flags: t.flags.as_ptr(),
            lo: t.lo.as_ptr(),
            hi: t.hi.as_ptr(),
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
            std::ptr::copy_nonoverlapping(self.lo.add(s), dst.lo.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(self.hi.add(s), dst.hi.as_ptr().add(d), c);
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
        t.kind.reserve(n);
        t.flags.reserve(n);
        t.lo.reserve(n);
        t.hi.reserve(n);
        t.aux.reserve(n);
        t.ctx.reserve(n);
        let kp = t.kind.as_mut_ptr();
        let fp = t.flags.as_mut_ptr();
        let lp = t.lo.as_mut_ptr();
        let hp = t.hi.as_mut_ptr();
        let ap = t.aux.as_mut_ptr();
        let cp = t.ctx.as_mut_ptr();
        let src = SrcCols { kind: kp, flags: fp, lo: lp, hi: hp, aux: ap, ctx: cp, len: base };
        // SAFETY: `n` elements of every column were reserved past `base`.
        let cols = unsafe {
            Cols {
                kind: concorde_cpu::RawSlice::new(kp.add(base), n),
                flags: concorde_cpu::RawSlice::new(fp.add(base), n),
                lo: concorde_cpu::RawSlice::new(lp.add(base), n),
                hi: concorde_cpu::RawSlice::new(hp.add(base), n),
                aux: concorde_cpu::RawSlice::new(ap.add(base), n),
                ctx: concorde_cpu::RawSlice::new(cp.add(base), n),
            }
        };
        (src, cols)
    }
}

/// Copies `c` tokens from `src[s..s + c]` into `dst[d..d + c]`, filling `ctx` with `fill_ctx` if `Some` or copying
/// `src.ctx` otherwise, using only raw pointers (zero `&[T]`/`&mut [T]` aliasing over a shared `Vec` allocation).
#[inline]
unsafe fn copy_run(src: SrcCols, s: usize, dst: &Cols, d: usize, c: usize, fill_ctx: Option<u32>) {
    if c == 0 {
        return;
    }
    assert!(s + c <= src.len && d + c <= dst.kind.len());
    // SAFETY: bounds checked above; caller guarantees disjoint ranges and exclusive ownership of `dst[d..d + c]`.
    unsafe {
        if c == 1 {
            *dst.kind.as_ptr().add(d) = *src.kind.add(s);
            *dst.flags.as_ptr().add(d) = *src.flags.add(s);
            *dst.lo.as_ptr().add(d) = *src.lo.add(s);
            *dst.hi.as_ptr().add(d) = *src.hi.add(s);
            *dst.aux.as_ptr().add(d) = *src.aux.add(s);
            *dst.ctx.as_ptr().add(d) = fill_ctx.unwrap_or_else(|| *src.ctx.add(s));
        } else if c <= 8 {
            if let Some(ctx_val) = fill_ctx {
                for k in 0..c {
                    *dst.kind.as_ptr().add(d + k) = *src.kind.add(s + k);
                    *dst.flags.as_ptr().add(d + k) = *src.flags.add(s + k);
                    *dst.lo.as_ptr().add(d + k) = *src.lo.add(s + k);
                    *dst.hi.as_ptr().add(d + k) = *src.hi.add(s + k);
                    *dst.aux.as_ptr().add(d + k) = *src.aux.add(s + k);
                    *dst.ctx.as_ptr().add(d + k) = ctx_val;
                }
            } else {
                for k in 0..c {
                    *dst.kind.as_ptr().add(d + k) = *src.kind.add(s + k);
                    *dst.flags.as_ptr().add(d + k) = *src.flags.add(s + k);
                    *dst.lo.as_ptr().add(d + k) = *src.lo.add(s + k);
                    *dst.hi.as_ptr().add(d + k) = *src.hi.add(s + k);
                    *dst.aux.as_ptr().add(d + k) = *src.aux.add(s + k);
                    *dst.ctx.as_ptr().add(d + k) = *src.ctx.add(s + k);
                }
            }
        } else {
            std::ptr::copy_nonoverlapping(src.kind.add(s), dst.kind.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.flags.add(s), dst.flags.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.lo.add(s), dst.lo.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.hi.add(s), dst.hi.as_ptr().add(d), c);
            std::ptr::copy_nonoverlapping(src.aux.add(s), dst.aux.as_ptr().add(d), c);
            if let Some(ctx_val) = fill_ctx {
                std::slice::from_raw_parts_mut(dst.ctx.as_ptr().add(d), c).fill(ctx_val);
            } else {
                std::ptr::copy_nonoverlapping(src.ctx.add(s), dst.ctx.as_ptr().add(d), c);
            }
        }
    }
}

/// Applies the end-of-op `!PF_CONT` (`& !F_JOINT`) and `PF_ALONE` (`| F_ALONE`) flag adjustments in one RMW.
#[inline]
unsafe fn finish_flags(flags: concorde_cpu::RawSlice<u8>, last: usize, w0: u32, is_last_op: bool) {
    let cont = w0 & PF_CONT != 0 && !is_last_op;
    let alone = w0 & PF_ALONE != 0;
    if !cont || alone {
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
    let remap = |c: u32| if c >= old_base { c.wrapping_add(delta) } else { c };
    let last_idx = ops.len().saturating_sub(1);
    for (n, o) in ops.iter().enumerate() {
        let w0 = o[0];
        let op_ = w0 & 0xFF;
        let d = at + o[5] as usize;
        match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                let fill_ctx = (op_ == P_COPY_DEF).then(|| remap(o[4]));
                // SAFETY: caller guarantees `src[s..s + c]` and `dst[d..d + c]` are in bounds and disjoint.
                unsafe {
                    copy_run(src, s, dst, d, c, fill_ctx);
                    if c > 0 {
                        finish_flags(dst.flags, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            _ => {
                assert!(d < dst.kind.len());
                let mut fl = (w0 >> 16 & 255) as u8;
                if !(w0 & PF_CONT != 0 && n != last_idx) {
                    fl &= !F_JOINT;
                }
                if w0 & PF_ALONE != 0 {
                    fl |= F_ALONE;
                }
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

/// `write_plan_raw` for a plan made with `plan_entry_in`: definition tokens from `def`, argument tokens from `args`.
///
/// # Safety
/// As `write_plan_raw`, for both sources.
pub unsafe fn write_plan_raw_in(ops: &[PlanOp], def: SrcCols, args: SrcCols, dst: &Cols, at: usize) {
    let last_idx = ops.len().saturating_sub(1);
    for (n, o) in ops.iter().enumerate() {
        let w0 = o[0];
        let op_ = w0 & 0xFF;
        let d = at + o[5] as usize;
        match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                let (src, fill_ctx) = if op_ == P_COPY_DEF { (def, Some(o[4])) } else { (args, None) };
                // SAFETY: caller guarantees `src[s..s + c]` and `dst[d..d + c]` are in bounds and disjoint.
                unsafe {
                    copy_run(src, s, dst, d, c, fill_ctx);
                    if c > 0 {
                        finish_flags(dst.flags, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            _ => {
                assert!(d < dst.kind.len());
                let mut fl = (w0 >> 16 & 255) as u8;
                if !(w0 & PF_CONT != 0 && n != last_idx) {
                    fl &= !F_JOINT;
                }
                if w0 & PF_ALONE != 0 {
                    fl |= F_ALONE;
                }
                unsafe {
                    *dst.kind.as_ptr().add(d) = (w0 >> 8 & 255) as u8;
                    *dst.flags.as_ptr().add(d) = fl;
                    *dst.lo.as_ptr().add(d) = o[1];
                    *dst.hi.as_ptr().add(d) = o[2];
                    *dst.aux.as_ptr().add(d) = o[3];
                    *dst.ctx.as_ptr().add(d) = o[4];
                }
            }
        }
    }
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
                        finish_flags(flags, d + c - 1, w0, n == last_idx);
                    }
                }
            }
            _ => {
                assert!(d < kind.len());
                let mut fl = (w0 >> 16 & 255) as u8;
                if !(w0 & PF_CONT != 0 && n != last_idx) {
                    fl &= !F_JOINT;
                }
                if w0 & PF_ALONE != 0 {
                    fl |= F_ALONE;
                }
                unsafe {
                    *kind.as_ptr().add(d) = (w0 >> 8 & 255) as u8;
                    *flags.as_ptr().add(d) = fl;
                    *aux.as_ptr().add(d) = o[3];
                }
            }
        }
    }
}
