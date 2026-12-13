//! Boolean matrix products on SME2's `bmopa` (one-bit outer products), and the closure by squarings built on them:
//! the matrix-unit side of the proof (docs/TRANSISTORS.md, "The proofs").
//!
//! `bmopa za.s, zn.s, zm.s` adds `popcount(!(zn[i] ^ zm[j]))` over 32-bit elements to `za[i][j]`, 16 x 16 at once. The
//! AND count the boolean product needs follows from it: over `kw` words, `sum popcount(a & b) = (pop(a) + pop(b) -
//! (32 kw - S)) / 2` where `S` is the accumulated XNOR count, so `c[i][j] = 1` exactly when `pop(row i of A) +
//! pop(column j of B) + S > 32 kw`.
//!
//! Layout: `A` by rows and `B` by columns (the rows of its transpose), both as panels of 16 rows: panel `p`, word `k`
//! holds the `k`th 32-bit word of each of its 16 rows, contiguous, so one 64-byte load fills a Z register. A kernel
//! call computes a 32 x 32 block of `C` (four tiles) over all `kw` words and stores the 1,024 counts; NEON thresholds
//! them into bits. A squaring computes `C = R R` and `C^T = R^T R^T` (the same panels, swapped) so no transpose is
//! needed between squarings.

use crate::cfg::Bits;

/// Panels of a bit matrix's rows: `n32 / 16` panels of `kw` words of 16 rows.
pub struct Panels {
    pub n: usize,
    pub kw: usize,
    pub words: Vec<u32>,
    /// Population of each row (0 past `n`).
    pub pop: Vec<i32>,
}

impl Panels {
    pub fn of(m: &Bits) -> Panels {
        let n32 = m.n.next_multiple_of(32).max(32);
        let kw = n32 / 32;
        let mut words = vec![0u32; n32 / 16 * kw * 16];
        let mut pop = vec![0i32; n32];
        for (i, pi) in pop.iter_mut().enumerate().take(m.n) {
            let row = m.row(i);
            let (p, r) = (i / 16, i % 16);
            for k in 0..kw {
                let w = (row[k / 2] >> (32 * (k % 2))) as u32;
                words[(p * kw + k) * 16 + r] = w;
            }
            *pi = row.iter().map(|w| w.count_ones() as i32).sum();
        }
        Panels { n: m.n, kw, words, pop }
    }
}

/// The 32 x 32 block of XNOR counts of row panels `a0`, `a0 + 1` of `a` against column panels `b0`, `b0 + 1` of `b`:
/// `out[t * 256 + r * 16 + c]` for tile `t` = (a panel, b panel) in the order (0,0), (0,1), (1,0), (1,1).
#[inline(never)]
fn block(a: &Panels, a0: usize, b: &Panels, b0: usize, out: &mut [i32; 1024]) {
    let kw = a.kw;
    debug_assert_eq!(kw, b.kw);
    let pa0 = a.words[a0 * kw * 16..].as_ptr();
    let pa1 = a.words[(a0 + 1) * kw * 16..].as_ptr();
    let pb0 = b.words[b0 * kw * 16..].as_ptr();
    let pb1 = b.words[(b0 + 1) * kw * 16..].as_ptr();
    unsafe {
        std::arch::asm!(
            ".arch_extension sme2",
            "smstart",
            "zero {{za}}",
            "ptrue p0.s",
            "2:",
            "ld1w {{z0.s}}, p0/z, [{a0}]",
            "ld1w {{z1.s}}, p0/z, [{a1}]",
            "ld1w {{z2.s}}, p0/z, [{b0}]",
            "ld1w {{z3.s}}, p0/z, [{b1}]",
            "bmopa za0.s, p0/m, p0/m, z0.s, z2.s",
            "bmopa za1.s, p0/m, p0/m, z0.s, z3.s",
            "bmopa za2.s, p0/m, p0/m, z1.s, z2.s",
            "bmopa za3.s, p0/m, p0/m, z1.s, z3.s",
            "add {a0}, {a0}, #64",
            "add {a1}, {a1}, #64",
            "add {b0}, {b0}, #64",
            "add {b1}, {b1}, #64",
            "subs {k}, {k}, #1",
            "b.ne 2b",
            "mov w12, #0",
            "3:",
            "st1w {{za0h.s[w12, 0]}}, p0, [{o}]",
            "add {t}, {o}, #1024",
            "st1w {{za1h.s[w12, 0]}}, p0, [{t}]",
            "add {t}, {o}, #2048",
            "st1w {{za2h.s[w12, 0]}}, p0, [{t}]",
            "add {t}, {o}, #3072",
            "st1w {{za3h.s[w12, 0]}}, p0, [{t}]",
            "add {o}, {o}, #64",
            "add w12, w12, #1",
            "cmp w12, #16",
            "b.ne 3b",
            "smstop",
            a0 = inout(reg) pa0 => _,
            a1 = inout(reg) pa1 => _,
            b0 = inout(reg) pb0 => _,
            b1 = inout(reg) pb1 => _,
            k = inout(reg) kw => _,
            o = inout(reg) out.as_mut_ptr() => _,
            t = out(reg) _,
            out("x12") _,
            out("v0") _, out("v1") _, out("v2") _, out("v3") _, out("v4") _, out("v5") _, out("v6") _, out("v7") _,
            out("v8") _, out("v9") _, out("v10") _, out("v11") _, out("v12") _, out("v13") _, out("v14") _,
            out("v15") _, out("v16") _, out("v17") _, out("v18") _, out("v19") _, out("v20") _, out("v21") _,
            out("v22") _, out("v23") _, out("v24") _, out("v25") _, out("v26") _, out("v27") _, out("v28") _,
            out("v29") _, out("v30") _, out("v31") _,
            out("p0") _, out("ffr") _,
            options(nostack),
        );
    }
}

/// 16 bits: lane `c` set where `s[c] + colpop[c] > thr` (NEON).
#[inline(always)]
fn row_bits(s: &[i32], colpop: &[i32], thr: i32) -> u16 {
    use std::arch::aarch64::*;
    unsafe {
        let t = vdupq_n_s32(thr);
        let g = |k: usize| vcgtq_s32(vaddq_s32(vld1q_s32(s.as_ptr().add(k)), vld1q_s32(colpop.as_ptr().add(k))), t);
        let (m0, m1, m2, m3) = (g(0), g(4), g(8), g(12));
        let lo = vcombine_u16(vmovn_u32(m0), vmovn_u32(m1));
        let hi = vcombine_u16(vmovn_u32(m2), vmovn_u32(m3));
        let b = vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
        let w = vandq_u8(b, vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr()));
        let s1 = vpaddq_u8(w, w);
        let s2 = vpaddq_u8(s1, s1);
        let s3 = vpaddq_u8(s2, s2);
        vgetq_lane_u16::<0>(vreinterpretq_u16_u8(s3))
    }
}

/// C = A B, with `a` the panels of A's rows and `b` the panels of B's columns (B^T's rows).
pub fn product(a: &Panels, b: &Panels) -> Bits {
    let n = a.n;
    let mut c = Bits::new(n);
    let panels = a.words.len() / (a.kw * 16);
    let thr0 = 32 * a.kw as i32;
    let mut out = [0i32; 1024];
    for ap in (0..panels).step_by(2) {
        for bp in (0..panels).step_by(2) {
            block(a, ap, b, bp, &mut out);
            for t in 0..4 {
                let (pi, pj) = (ap + t / 2, bp + t % 2);
                let colpop = &b.pop[pj * 16..pj * 16 + 16];
                for r in 0..16 {
                    let i = pi * 16 + r;
                    if i >= n {
                        break;
                    }
                    let bits = row_bits(&out[t * 256 + r * 16..t * 256 + r * 16 + 16], colpop, thr0 - a.pop[i]);
                    let j0 = pj * 16;
                    if j0 < n {
                        let keep = if j0 + 16 <= n { 0xFFFF } else { (1u32 << (n - j0)) - 1 } as u16;
                        c.rows[i * c.w + j0 / 64] |= ((bits & keep) as u64) << (j0 % 64);
                    }
                }
            }
        }
    }
    c
}

/// The transpose of a bit matrix (for the first squaring only; later ones get it from the product).
pub fn transpose(m: &Bits) -> Bits {
    let mut t = Bits::new(m.n);
    for i in 0..m.n {
        for (wi, &w) in m.row(i).iter().enumerate() {
            let mut x = w;
            while x != 0 {
                let j = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                t.set(j, i);
            }
        }
    }
    t
}

/// `k` boolean squarings of `r` on SME2: each computes `R R` and `R^T R^T`.
pub fn squarings(r: &Bits, k: usize) -> Bits {
    let mut m = r.clone();
    let mut mt = transpose(r);
    for _ in 0..k {
        let (pm, pt) = (Panels::of(&m), Panels::of(&mt));
        let next = product(&pm, &pt);
        let next_t = product(&pt, &pm);
        m = next;
        mt = next_t;
    }
    m
}
