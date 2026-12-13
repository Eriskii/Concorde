//! A real bitset dataflow problem for every std function: the liveness of frame slots over each function's blocks,
//! from the std hello build's lowered module (`CONCORDE_DUMP_MODULE`). It has the shape of the borrow checker's
//! problems (gen/kill sets per block, OR over the neighbours, a fixed point) and of the liveness a register-caching
//! code generator needs (`docs/FLOOR.md`, task 6).
//!
//! The facts of a function are the distinct slot offsets its ops name as operands (`IR.md`'s `s` columns), numbered
//! densely in offset order; an offset whose address is taken (`FrameAddr`) is not a fact. Overlapping byte ranges (an
//! `I128` slot and an `I64` slot inside it) are separate facts: this sizes the dataflow engine on real control flow and
//! real gen/kill densities; it is not a verified analysis of the code.
//!
//! Liveness is backward: `out[b] = OR over successors s of in[s]`, `in[b] = use[b] | (out[b] & !def[b])`, where `use`
//! holds the slots a block reads before writing them and `def` the slots it writes.

use concorde_codegen::ir::LPAD_CATCH;
use concorde_codegen::opcodes::*;

/// The dump with every op field (`concorde_hw::cfg::Module` drops `ty`).
pub struct Ops {
    pub code: Vec<u8>,
    pub ty: Vec<u8>,
    pub d: Vec<u32>,
    pub a: Vec<u32>,
    pub b: Vec<u32>,
    pub funcs: Vec<u32>,
    pub blocks: Vec<u32>,
}

fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

impl Ops {
    pub fn load(path: &std::path::Path) -> Result<Ops, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if raw.len() < 32 || &raw[..8] != b"CCMOD1\0\0" {
            return Err(format!("{}: not a module dump", path.display()));
        }
        let (n, nf, nb) = (u64_at(&raw, 8) as usize, u64_at(&raw, 16) as usize, u64_at(&raw, 24) as usize);
        let mut m = Ops {
            code: Vec::with_capacity(n),
            ty: Vec::with_capacity(n),
            d: Vec::with_capacity(n),
            a: Vec::with_capacity(n),
            b: Vec::with_capacity(n),
            funcs: vec![],
            blocks: vec![],
        };
        let mut at = 32;
        for _ in 0..n {
            m.code.push(raw[at]);
            m.ty.push(raw[at + 1]);
            m.d.push(u32_at(&raw, at + 4));
            m.a.push(u32_at(&raw, at + 8));
            m.b.push(u32_at(&raw, at + 12));
            at += 16;
        }
        m.funcs = (0..nf).map(|i| u32_at(&raw, at + 4 * i)).collect();
        at += 4 * nf;
        m.blocks = (0..nb).map(|i| u32_at(&raw, at + 4 * i)).collect();
        Ok(m)
    }

    pub fn len(&self) -> usize {
        self.code.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }
}

pub fn is_term(code: u8) -> bool {
    matches!(code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND)
}

/// The block id an op leaves for (as `concorde-lower` `coro_live::Flow::exit`).
pub fn exit(code: u8, d: u32, a: u32, b: u32) -> Option<u32> {
    match code {
        OP_BR => Some(a),
        OP_JMPNZ | OP_JMPZ => Some(b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(d),
        OP_CALL | OP_CALLIND | OP_CALLEXT => {
            let p = b & !LPAD_CATCH;
            (p != 0).then(|| p - 1)
        }
        _ => None,
    }
}

const NO: u32 = u32::MAX;

/// The slots an op reads and writes (`IR.md`'s operand table), at most three and two; `NO` pads.
pub fn roles(code: u8, ty: u8, d: u32, a: u32, b: u32) -> ([u32; 3], [u32; 2]) {
    let size = 1u32 << TY_LOG2[(ty as usize).min(N_TY - 1)];
    match code {
        OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_PARAM | OP_PARAMF | OP_RETVAL | OP_RETVALF
        | OP_PARAMSTK | OP_PARAMADDR | OP_TLSADDR => ([NO; 3], [d, NO]),
        OP_COPY | OP_COPYN | OP_LOAD => ([a, NO, NO], [d, NO]),
        OP_MEMCPY | OP_STORE | OP_ATOMIC_STORE => ([d, a, NO], [NO; 2]),
        OP_PTRIDX | OP_ADD..=OP_SREM | OP_ICMP_EQ..=OP_ICMP_SLE | OP_FADD..=OP_FDIV | OP_FCMP_EQ..=OP_FCMP_GE => {
            ([a, b, NO], [d, NO])
        }
        OP_ADDOVF_U..=OP_MULOVF_S => ([a, b, NO], [d, d.wrapping_add(size)]),
        OP_ADDI..=OP_ASHRI | OP_NEG..=OP_TRUNC | OP_FNEG | OP_FSQRT | OP_SITOFP..=OP_FPTRUNC => ([a, NO, NO], [d, NO]),
        OP_JMPNZ | OP_JMPZ | OP_RETI | OP_ARG | OP_ARGS | OP_ARGF | OP_CALLIND | OP_ARGSTK | OP_VLD | OP_ZLD
        | OP_TAILCALLIND => ([a, NO, NO], [NO; 2]),
        OP_JMP_EQ..=OP_JMP_SLE => ([a, b, NO], [NO; 2]),
        OP_ATOMIC_LOAD => ([a, NO, NO], [d, NO]),
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => ([a, b, NO], [d, NO]),
        OP_ATOMIC_CAS => ([a, b, b.wrapping_add(size)], [d, d.wrapping_add(size)]),
        OP_VST | OP_ZST => ([d, NO, NO], [NO; 2]),
        _ => ([NO; 3], [NO; 2]),
    }
}

/// One function's problem: blocks `b0..b0 + nb` of the global arrays, bitsets of `w` words starting at word `word0`
/// (block `i`'s at `word0 + i * w`), `facts` facts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Func {
    pub b0: u32,
    pub nb: u32,
    pub w: u32,
    pub word0: u32,
    pub facts: u32,
    /// Ops of the function (for the producer's cost).
    pub ops: u32,
}

/// Every function's liveness problem, flat.
pub struct Problems {
    pub funcs: Vec<Func>,
    /// Successors of global block `g`: `succ[succ_lo[g]..succ_lo[g + 1]]`, local block indices, sorted, no duplicates.
    pub succ_lo: Vec<u32>,
    pub succ: Vec<u32>,
    /// Upward-exposed uses (gen) and definitions (kill), `w` words per block.
    pub uses: Vec<u64>,
    pub defs: Vec<u64>,
    /// Edges whose target was outside their function (dropped; 0 expected).
    pub outside: usize,
}

impl Problems {
    pub fn words(&self) -> usize {
        self.uses.len()
    }

    pub fn blocks(&self) -> usize {
        self.succ_lo.len() - 1
    }

    pub fn succ_of(&self, f: &Func, i: usize) -> &[u32] {
        let g = f.b0 as usize + i;
        &self.succ[self.succ_lo[g] as usize..self.succ_lo[g + 1] as usize]
    }
}

/// Cuts the module into functions and blocks (blocks placed by their first op, as `concorde_hw::cfg::graphs` does)
/// and builds every function's liveness problem.
pub fn build(m: &Ops) -> Problems {
    let n_ops = m.len() as u32;
    let mut fs: Vec<(u32, usize)> = m.funcs.iter().enumerate().map(|(f, &lo)| (lo, f)).collect();
    fs.sort_unstable();
    let mut bs: Vec<(u32, u32)> = m.blocks.iter().enumerate().map(|(id, &s)| (s, id as u32)).collect();
    bs.sort_unstable();
    let mut place = vec![(NO, NO); m.blocks.len()];
    let mut members: Vec<Vec<u32>> = vec![vec![]; m.funcs.len()];
    for &(s, id) in &bs {
        let k = fs.partition_point(|&(lo, _)| lo <= s);
        if k == 0 {
            continue;
        }
        let f = fs[k - 1].1;
        place[id as usize] = (f as u32, members[f].len() as u32);
        members[f].push(id);
    }
    let mut hi_of = vec![n_ops; m.funcs.len()];
    for w in fs.windows(2) {
        hi_of[w[0].1] = w[1].0;
    }
    let mut p = Problems { funcs: vec![], succ_lo: vec![0], succ: vec![], uses: vec![], defs: vec![], outside: 0 };
    let mut slots: Vec<u32> = vec![];
    let mut escaped: Vec<u32> = vec![];
    let mut ranges: Vec<(u32, u32)> = vec![];
    for f in 0..m.funcs.len() {
        let ids = &members[f];
        let nb = ids.len();
        // Block op ranges (up to and including the first terminator) and successors.
        ranges.clear();
        let b0 = p.succ_lo.len() as u32 - 1;
        for lb in 0..nb {
            let s = m.blocks[ids[lb] as usize];
            let e = if lb + 1 < nb { m.blocks[ids[lb + 1] as usize] } else { hi_of[f] }.min(n_ops);
            let mut ended = false;
            let mut end = e;
            let first = p.succ.len();
            for i in s..e {
                let i = i as usize;
                if let Some(t) = exit(m.code[i], m.d[i], m.a[i], m.b[i]) {
                    match place.get(t as usize) {
                        Some(&(tf, tl)) if tf == f as u32 => p.succ.push(tl),
                        _ => p.outside += 1,
                    }
                }
                if is_term(m.code[i]) {
                    ended = true;
                    end = i as u32 + 1;
                    break;
                }
            }
            if !ended && lb + 1 < nb {
                p.succ.push(lb as u32 + 1);
            }
            p.succ[first..].sort_unstable();
            let mut k = first;
            for j in first..p.succ.len() {
                if j == first || p.succ[j] != p.succ[k - 1] {
                    p.succ[k] = p.succ[j];
                    k += 1;
                }
            }
            p.succ.truncate(k);
            p.succ_lo.push(p.succ.len() as u32);
            ranges.push((s, end));
        }
        // Facts: the operand offsets, address-taken ones left out.
        slots.clear();
        escaped.clear();
        let (flo, fhi) = (m.funcs[f], hi_of[f].min(n_ops));
        for i in flo as usize..fhi as usize {
            if m.code[i] == OP_FRAMEADDR {
                escaped.push(m.a[i]);
            }
            let (r, w) = roles(m.code[i], m.ty[i], m.d[i], m.a[i], m.b[i]);
            slots.extend(r.iter().chain(&w).filter(|&&s| s != NO));
        }
        slots.sort_unstable();
        slots.dedup();
        escaped.sort_unstable();
        escaped.dedup();
        slots.retain(|s| escaped.binary_search(s).is_err());
        let facts = slots.len();
        let w = facts.div_ceil(64).max(1);
        let word0 = p.uses.len();
        p.uses.resize(word0 + nb * w, 0);
        p.defs.resize(word0 + nb * w, 0);
        for (lb, &(s, e)) in ranges.iter().enumerate() {
            let base = word0 + lb * w;
            for i in s as usize..e as usize {
                let (r, wr) = roles(m.code[i], m.ty[i], m.d[i], m.a[i], m.b[i]);
                for &x in r.iter().filter(|&&x| x != NO) {
                    if let Ok(k) = slots.binary_search(&x) {
                        let (wi, bit) = (base + k / 64, 1u64 << (k % 64));
                        if p.defs[wi] & bit == 0 {
                            p.uses[wi] |= bit;
                        }
                    }
                }
                for &x in wr.iter().filter(|&&x| x != NO) {
                    if let Ok(k) = slots.binary_search(&x) {
                        p.defs[base + k / 64] |= 1u64 << (k % 64);
                    }
                }
            }
        }
        p.funcs.push(Func {
            b0,
            nb: nb as u32,
            w: w as u32,
            word0: word0 as u32,
            facts: facts as u32,
            ops: fhi.saturating_sub(flo),
        });
    }
    p
}

/// Round-robin over the blocks in reverse layout order until nothing changes (the CPU's way: bit words, few passes).
/// Writes `live_in` (the function's words) and returns the passes taken (the last one changes nothing).
pub fn solve_rr(p: &Problems, f: &Func, live_in: &mut [u64], out: &mut [u64]) -> u32 {
    let (nb, w, base) = (f.nb as usize, f.w as usize, f.word0 as usize);
    let lin = &mut live_in[base..base + nb * w];
    let uses = &p.uses[base..base + nb * w];
    let defs = &p.defs[base..base + nb * w];
    lin.copy_from_slice(uses);
    let out = &mut out[..w];
    let mut passes = 0;
    loop {
        passes += 1;
        let mut changed = false;
        for i in (0..nb).rev() {
            out.fill(0);
            for &s in p.succ_of(f, i) {
                let s = s as usize;
                for k in 0..w {
                    out[k] |= lin[s * w + k];
                }
            }
            for k in 0..w {
                let v = uses[i * w + k] | (out[k] & !defs[i * w + k]);
                if v != lin[i * w + k] {
                    lin[i * w + k] = v;
                    changed = true;
                }
            }
        }
        if !changed {
            return passes;
        }
    }
}

/// The same for a function of one word, registers only.
pub fn solve_rr1(p: &Problems, f: &Func, live_in: &mut [u64]) -> u32 {
    let (nb, base) = (f.nb as usize, f.word0 as usize);
    let lin = &mut live_in[base..base + nb];
    let uses = &p.uses[base..base + nb];
    let defs = &p.defs[base..base + nb];
    lin.copy_from_slice(uses);
    let mut passes = 0;
    loop {
        passes += 1;
        let mut changed = 0u64;
        for i in (0..nb).rev() {
            let mut out = 0u64;
            for &s in p.succ_of(f, i) {
                out |= lin[s as usize];
            }
            let v = uses[i] | (out & !defs[i]);
            changed |= v ^ lin[i];
            lin[i] = v;
        }
        if changed == 0 {
            return passes;
        }
    }
}

/// Every function, one thread: the CPU baseline. Returns the passes of every function.
pub fn solve_all(p: &Problems, live_in: &mut [u64]) -> Vec<u32> {
    let mut out = vec![0u64; p.funcs.iter().map(|f| f.w as usize).max().unwrap_or(1)];
    p.funcs
        .iter()
        .map(|f| if f.w == 1 { solve_rr1(p, f, live_in) } else { solve_rr(p, f, live_in, &mut out) })
        .collect()
}

/// Every function on `threads` threads (chunks of functions claimed from a counter); `live_in` is written in place.
pub fn solve_all_mt(p: &Problems, live_in: &mut [u64], threads: usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const CHUNK: usize = 256;
    let next = AtomicUsize::new(0);
    let ptr = live_in.as_mut_ptr() as usize;
    let len = live_in.len();
    let maxw = p.funcs.iter().map(|f| f.w as usize).max().unwrap_or(1);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                // SAFETY: every function writes only its own words, and each function is claimed once.
                let li = unsafe { std::slice::from_raw_parts_mut(ptr as *mut u64, len) };
                let mut out = vec![0u64; maxw];
                loop {
                    let c = next.fetch_add(1, Ordering::Relaxed) * CHUNK;
                    if c >= p.funcs.len() {
                        break;
                    }
                    for f in &p.funcs[c..(c + CHUNK).min(p.funcs.len())] {
                        if f.w == 1 {
                            solve_rr1(p, f, li);
                        } else {
                            solve_rr(p, f, li, &mut out);
                        }
                    }
                }
            });
        }
    });
}

/// Synchronous rounds (Jacobi): every block from the previous round's values, as a matrix product computes it. Round
/// `k` holds the uses at most `k` edges away, so `nb` rounds always reach the fixed point. Runs `rounds` rounds (the
/// GPU's and the engine's fixed count) or, with `rounds == 0`, until a round changes nothing; returns the rounds that
/// changed something.
pub fn solve_jacobi(p: &Problems, f: &Func, live_in: &mut [u64], rounds: u32) -> u32 {
    let (nb, w, base) = (f.nb as usize, f.w as usize, f.word0 as usize);
    let uses = &p.uses[base..base + nb * w];
    let defs = &p.defs[base..base + nb * w];
    let mut cur = uses.to_vec();
    let mut next = vec![0u64; nb * w];
    let cap = if rounds == 0 { nb as u32 + 1 } else { rounds };
    let mut changed_rounds = 0;
    for _ in 0..cap {
        for i in 0..nb {
            for k in 0..w {
                let mut o = 0u64;
                for &s in p.succ_of(f, i) {
                    o |= cur[s as usize * w + k];
                }
                next[i * w + k] = uses[i * w + k] | (o & !defs[i * w + k]);
            }
        }
        if next == cur {
            if rounds == 0 {
                break;
            }
        } else {
            changed_rounds += 1;
        }
        std::mem::swap(&mut cur, &mut next);
    }
    live_in[base..base + nb * w].copy_from_slice(&cur);
    changed_rounds
}

/// The twin of `fl_rr`: word `k` of function `f` alone, at most `pass_cap` passes. Returns the passes, or `u32::MAX`
/// if the last pass still changed something.
pub fn solve_rr_word(p: &Problems, f: &Func, k: usize, live_in: &mut [u64], pass_cap: u32) -> u32 {
    let (nb, w) = (f.nb as usize, f.w as usize);
    let base = f.word0 as usize + k;
    for i in 0..nb {
        live_in[base + i * w] = p.uses[base + i * w];
    }
    let mut changed = true;
    let mut passes = 0;
    while passes < pass_cap && changed {
        changed = false;
        for i in (0..nb).rev() {
            let mut o = 0u64;
            for &s in p.succ_of(f, i) {
                o |= live_in[base + s as usize * w];
            }
            let at = base + i * w;
            let v = p.uses[at] | (o & !p.defs[at]);
            if v != live_in[at] {
                live_in[at] = v;
                changed = true;
            }
        }
        passes += 1;
    }
    if changed { u32::MAX } else { passes }
}

/// A synthetic problem for the tests: `n` functions of 1..=`max_nb` blocks (a fall-through chain plus random forward
/// and backward edges, so loops) and 1..=`max_facts` facts with random sparse uses and definitions.
pub fn synthetic(n: usize, max_nb: u32, max_facts: u32, seed: u64) -> Problems {
    let mut rng = concorde_hw::util::Rng(seed);
    let mut p = Problems { funcs: vec![], succ_lo: vec![0], succ: vec![], uses: vec![], defs: vec![], outside: 0 };
    for _ in 0..n {
        let nb = 1 + rng.below(max_nb as u64) as usize;
        let facts = 1 + rng.below(max_facts as u64) as usize;
        let w = facts.div_ceil(64);
        let b0 = p.succ_lo.len() as u32 - 1;
        for i in 0..nb {
            let first = p.succ.len();
            if i + 1 < nb && rng.below(5) != 0 {
                p.succ.push(i as u32 + 1);
            }
            for _ in 0..rng.below(3) {
                p.succ.push(rng.below(nb as u64) as u32);
            }
            p.succ[first..].sort_unstable();
            let mut k = first;
            for j in first..p.succ.len() {
                if j == first || p.succ[j] != p.succ[k - 1] {
                    p.succ[k] = p.succ[j];
                    k += 1;
                }
            }
            p.succ.truncate(k);
            p.succ_lo.push(p.succ.len() as u32);
        }
        let word0 = p.uses.len();
        for _ in 0..nb {
            for k in 0..w {
                let valid = if (k + 1) * 64 <= facts { !0u64 } else { (1u64 << (facts % 64)) - 1 };
                let r = rng.next_u64() & rng.next_u64() & rng.next_u64();
                let d = rng.next_u64() & rng.next_u64();
                p.uses.push(r & !d & valid);
                p.defs.push(d & valid);
            }
        }
        p.funcs.push(Func { b0, nb: nb as u32, w: w as u32, word0: word0 as u32, facts: facts as u32, ops: 0 });
    }
    p
}
