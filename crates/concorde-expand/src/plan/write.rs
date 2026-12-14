//! Writing a plan: the tokens of its ops, appended to a `Toks` or written into a destination that several threads
//! fill at once.

use super::*;

/// Appends the plan's tokens to `t` (the invocation's tokens and the definition are read from the same buffer).
pub fn write_plan(plan: &PlanOut, t: &mut Toks) {
    let ops = &plan.ops;
    for (n, o) in ops.iter().enumerate() {
        let op_ = o[0] & 0xFF;
        let first = t.len();
        match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                for k in 0..o[2] {
                    let s = (o[1] + k) as usize;
                    let c = if op_ == P_COPY_DEF { o[4] } else { t.ctx[s] };
                    t.push(t.kind[s], t.flags[s], t.lo[s], t.hi[s], t.aux[s], c);
                }
            }
            _ => {
                t.push((o[0] >> 8 & 255) as u8, (o[0] >> 16 & 255) as u8, o[1], o[2], o[3], o[4]);
            }
        }
        let cont = o[0] & PF_CONT != 0 && n + 1 < ops.len();
        if !cont && t.len() > first {
            let last = t.len() - 1;
            t.flags[last] &= !F_JOINT;
        }
        if o[0] & PF_ALONE != 0 && t.len() > first {
            let last = t.len() - 1;
            t.flags[last] |= F_ALONE;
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
        let base = t.len();
        t.kind.reserve(n);
        t.flags.reserve(n);
        t.lo.reserve(n);
        t.hi.reserve(n);
        t.aux.reserve(n);
        t.ctx.reserve(n);
        // SAFETY: `n` elements of every column were reserved past `base`.
        unsafe {
            Cols {
                kind: concorde_cpu::RawSlice::new(t.kind.as_mut_ptr().add(base), n),
                flags: concorde_cpu::RawSlice::new(t.flags.as_mut_ptr().add(base), n),
                lo: concorde_cpu::RawSlice::new(t.lo.as_mut_ptr().add(base), n),
                hi: concorde_cpu::RawSlice::new(t.hi.as_mut_ptr().add(base), n),
                aux: concorde_cpu::RawSlice::new(t.aux.as_mut_ptr().add(base), n),
                ctx: concorde_cpu::RawSlice::new(t.ctx.as_mut_ptr().add(base), n),
            }
        }
    }
}

/// Writes the tokens of `ops` into `dst` starting at token `at`, reading the invocation and the definition from
/// `src`. Same result as `write_plan`, for destinations that are not a growing `Toks`.
///
/// # Safety
/// No other thread touches `dst[at..at + plan tokens]`, and `src` is not written meanwhile.
pub unsafe fn write_plan_raw(ops: &[PlanOp], src: &Toks, dst: &Cols, at: usize) {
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
    src: &Toks,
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
    for (n, o) in ops.iter().enumerate() {
        let op_ = o[0] & 0xFF;
        let d = at + o[5] as usize;
        let cnt = match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                let o_ctx = if op_ == P_COPY_DEF { remap(o[4]) } else { 0 };
                unsafe {
                    if c <= 8 {
                        for k in 0..c {
                            dst.kind.set(d + k, src.kind[s + k]);
                            dst.flags.set(d + k, src.flags[s + k]);
                            dst.lo.set(d + k, src.lo[s + k]);
                            dst.hi.set(d + k, src.hi[s + k]);
                            dst.aux.set(d + k, src.aux[s + k]);
                            dst.ctx.set(d + k, if op_ == P_COPY_DEF { o_ctx } else { src.ctx[s + k] });
                        }
                    } else {
                        dst.kind.slice_mut(d, d + c).copy_from_slice(&src.kind[s..s + c]);
                        dst.flags.slice_mut(d, d + c).copy_from_slice(&src.flags[s..s + c]);
                        dst.lo.slice_mut(d, d + c).copy_from_slice(&src.lo[s..s + c]);
                        dst.hi.slice_mut(d, d + c).copy_from_slice(&src.hi[s..s + c]);
                        dst.aux.slice_mut(d, d + c).copy_from_slice(&src.aux[s..s + c]);
                        let ctx = dst.ctx.slice_mut(d, d + c);
                        if op_ == P_COPY_DEF {
                            ctx.fill(o_ctx);
                        } else {
                            ctx.copy_from_slice(&src.ctx[s..s + c]);
                        }
                    }
                }
                c
            }
            _ => {
                unsafe {
                    dst.kind.set(d, (o[0] >> 8 & 255) as u8);
                    dst.flags.set(d, (o[0] >> 16 & 255) as u8);
                    dst.lo.set(d, o[1]);
                    dst.hi.set(d, o[2]);
                    dst.aux.set(d, o[3]);
                    dst.ctx.set(d, remap(o[4]));
                }
                1
            }
        };
        let cont = o[0] & PF_CONT != 0 && n + 1 < ops.len();
        if !cont && cnt > 0 {
            unsafe { dst.flags.set(d + cnt - 1, dst.flags.get(d + cnt - 1) & !F_JOINT) };
        }
        if o[0] & PF_ALONE != 0 && cnt > 0 {
            unsafe { dst.flags.set(d + cnt - 1, dst.flags.get(d + cnt - 1) | F_ALONE) };
        }
    }
}

/// `write_plan_raw` for a plan made with `plan_entry_in`: definition tokens from `def`, argument tokens from `src`.
///
/// # Safety
/// As `write_plan_raw`, for both sources.
pub unsafe fn write_plan_raw_in(ops: &[PlanOp], def: &Toks, args: &Toks, dst: &Cols, at: usize) {
    for (n, o) in ops.iter().enumerate() {
        let op_ = o[0] & 0xFF;
        let d = at + o[5] as usize;
        let cnt = match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                let src = if op_ == P_COPY_DEF { def } else { args };
                unsafe {
                    if c <= 8 {
                        for k in 0..c {
                            dst.kind.set(d + k, src.kind[s + k]);
                            dst.flags.set(d + k, src.flags[s + k]);
                            dst.lo.set(d + k, src.lo[s + k]);
                            dst.hi.set(d + k, src.hi[s + k]);
                            dst.aux.set(d + k, src.aux[s + k]);
                            dst.ctx.set(d + k, if op_ == P_COPY_DEF { o[4] } else { src.ctx[s + k] });
                        }
                    } else {
                        dst.kind.slice_mut(d, d + c).copy_from_slice(&src.kind[s..s + c]);
                        dst.flags.slice_mut(d, d + c).copy_from_slice(&src.flags[s..s + c]);
                        dst.lo.slice_mut(d, d + c).copy_from_slice(&src.lo[s..s + c]);
                        dst.hi.slice_mut(d, d + c).copy_from_slice(&src.hi[s..s + c]);
                        dst.aux.slice_mut(d, d + c).copy_from_slice(&src.aux[s..s + c]);
                        let ctx = dst.ctx.slice_mut(d, d + c);
                        if op_ == P_COPY_DEF {
                            ctx.fill(o[4]);
                        } else {
                            ctx.copy_from_slice(&src.ctx[s..s + c]);
                        }
                    }
                }
                c
            }
            _ => {
                unsafe {
                    dst.kind.set(d, (o[0] >> 8 & 255) as u8);
                    dst.flags.set(d, (o[0] >> 16 & 255) as u8);
                    dst.lo.set(d, o[1]);
                    dst.hi.set(d, o[2]);
                    dst.aux.set(d, o[3]);
                    dst.ctx.set(d, o[4]);
                }
                1
            }
        };
        let cont = o[0] & PF_CONT != 0 && n + 1 < ops.len();
        if !cont && cnt > 0 {
            unsafe { dst.flags.set(d + cnt - 1, dst.flags.get(d + cnt - 1) & !F_JOINT) };
        }
        if o[0] & PF_ALONE != 0 && cnt > 0 {
            unsafe { dst.flags.set(d + cnt - 1, dst.flags.get(d + cnt - 1) | F_ALONE) };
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
    for (n, o) in ops.iter().enumerate() {
        let op_ = o[0] & 0xFF;
        let d = at + o[5] as usize;
        let cnt = match op_ {
            P_COPY_DEF | P_COPY_ARG => {
                let (s, c) = (o[1] as usize, o[2] as usize);
                unsafe {
                    if c <= 8 {
                        for k in 0..c {
                            kind.set(d + k, src.kind[s + k]);
                            flags.set(d + k, src.flags[s + k]);
                            aux.set(d + k, src.aux[s + k]);
                        }
                    } else {
                        kind.slice_mut(d, d + c).copy_from_slice(&src.kind[s..s + c]);
                        flags.slice_mut(d, d + c).copy_from_slice(&src.flags[s..s + c]);
                        aux.slice_mut(d, d + c).copy_from_slice(&src.aux[s..s + c]);
                    }
                }
                c
            }
            _ => {
                unsafe {
                    kind.set(d, (o[0] >> 8 & 255) as u8);
                    flags.set(d, (o[0] >> 16 & 255) as u8);
                    aux.set(d, o[3]);
                }
                1
            }
        };
        let cont = o[0] & PF_CONT != 0 && n + 1 < ops.len();
        if !cont && cnt > 0 {
            unsafe { flags.set(d + cnt - 1, flags.get(d + cnt - 1) & !F_JOINT) };
        }
        if o[0] & PF_ALONE != 0 && cnt > 0 {
            unsafe { flags.set(d + cnt - 1, flags.get(d + cnt - 1) | F_ALONE) };
        }
    }
}
