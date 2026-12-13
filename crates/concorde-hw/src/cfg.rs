//! Real control flow: the std hello build's lowered module (`CONCORDE_DUMP_MODULE`, written by the driver's dev aids)
//! cut into one control-flow graph per function, and the reflexive-transitive closure of each (which block reaches
//! which: what a borrow checker asks of every loan, a liveness pass of every use), computed three ways on the CPU.
//!
//! Edges are lowering's (`concorde-lower` `coro_live.rs`, `Flow::exit`): `Br` (and its fall into nothing), the
//! conditional jumps, a call's landing pad, and the fall into the next block when a block ends without a terminator.

use concorde_codegen::ir::LPAD_CATCH;
use concorde_codegen::opcodes::*;

/// The dump: ops as `(code, d, a, b)`, the first op of every function and block.
pub struct Module {
    pub code: Vec<u8>,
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

impl Module {
    pub fn load(path: &std::path::Path) -> Result<Module, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if raw.len() < 32 || &raw[..8] != b"CCMOD1\0\0" {
            return Err(format!("{}: not a module dump", path.display()));
        }
        let (n_ops, n_funcs, n_blocks) =
            (u64_at(&raw, 8) as usize, u64_at(&raw, 16) as usize, u64_at(&raw, 24) as usize);
        let mut at = 32;
        let mut m = Module {
            code: Vec::with_capacity(n_ops),
            d: Vec::with_capacity(n_ops),
            a: Vec::with_capacity(n_ops),
            b: Vec::with_capacity(n_ops),
            funcs: vec![],
            blocks: vec![],
        };
        for _ in 0..n_ops {
            m.code.push(raw[at]);
            m.d.push(u32_at(&raw, at + 4));
            m.a.push(u32_at(&raw, at + 8));
            m.b.push(u32_at(&raw, at + 12));
            at += 16;
        }
        m.funcs = (0..n_funcs).map(|i| u32_at(&raw, at + 4 * i)).collect();
        at += 4 * n_funcs;
        m.blocks = (0..n_blocks).map(|i| u32_at(&raw, at + 4 * i)).collect();
        Ok(m)
    }
}

fn is_term(code: u8) -> bool {
    matches!(code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND)
}

/// The block id an op leaves for, if any (as `coro_live::Flow::exit`).
fn exit(code: u8, d: u32, a: u32, b: u32) -> Option<u32> {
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

/// One function's control flow: `n` blocks, successors by local block index (sorted, no duplicates).
#[derive(Clone, Debug, Default)]
pub struct Cfg {
    pub n: usize,
    pub succ: Vec<Vec<u32>>,
}

impl Cfg {
    pub fn edges(&self) -> usize {
        self.succ.iter().map(|s| s.len()).sum()
    }
}

/// Every function's graph (in function order), and the number of edges whose target was outside the function
/// (dropped; 0 expected). Block ids are in creation order, not op order: blocks are placed by their first op, each in
/// the function whose ops hold it, and a block's fall-through goes to the next block in op order.
pub fn graphs(m: &Module) -> (Vec<Cfg>, usize) {
    let n_ops = m.code.len() as u32;
    let mut fs: Vec<(u32, usize)> = m.funcs.iter().enumerate().map(|(f, &lo)| (lo, f)).collect();
    fs.sort_unstable();
    let mut bs: Vec<(u32, u32)> = m.blocks.iter().enumerate().map(|(id, &s)| (s, id as u32)).collect();
    bs.sort_unstable();
    // Per block id: (function, local index); blocks before the first function belong to none.
    const NO: u32 = u32::MAX;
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
    let mut out = Vec::with_capacity(m.funcs.len());
    let mut outside = 0;
    for f in 0..m.funcs.len() {
        let ids = &members[f];
        let n = ids.len();
        let mut g = Cfg { n, succ: vec![vec![]; n] };
        for lb in 0..n {
            let s = m.blocks[ids[lb] as usize];
            let e = if lb + 1 < n { m.blocks[ids[lb + 1] as usize] } else { hi_of[f] };
            let mut ended = false;
            for i in s..e.min(n_ops) {
                let i = i as usize;
                if let Some(t) = exit(m.code[i], m.d[i], m.a[i], m.b[i]) {
                    match place.get(t as usize) {
                        Some(&(tf, tl)) if tf == f as u32 => g.succ[lb].push(tl),
                        _ => outside += 1,
                    }
                }
                if is_term(m.code[i]) {
                    ended = true;
                    break;
                }
            }
            if !ended && lb + 1 < n {
                g.succ[lb].push(lb as u32 + 1);
            }
            g.succ[lb].sort_unstable();
            g.succ[lb].dedup();
        }
        out.push(g);
    }
    (out, outside)
}

/// A square bit matrix, rows of `w` words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bits {
    pub n: usize,
    pub w: usize,
    pub rows: Vec<u64>,
}

impl Bits {
    pub fn new(n: usize) -> Bits {
        let w = n.div_ceil(64).max(1);
        Bits { n, w, rows: vec![0; n * w] }
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize) {
        self.rows[i * self.w + j / 64] |= 1 << (j % 64);
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> bool {
        self.rows[i * self.w + j / 64] >> (j % 64) & 1 != 0
    }

    pub fn row(&self, i: usize) -> &[u64] {
        &self.rows[i * self.w..(i + 1) * self.w]
    }

    /// The graph's adjacency with the diagonal set (paths of length 0 and 1).
    pub fn reflexive(g: &Cfg) -> Bits {
        let mut m = Bits::new(g.n);
        for i in 0..g.n {
            m.set(i, i);
            for &j in &g.succ[i] {
                m.set(i, j as usize);
            }
        }
        m
    }

    /// 0/1 bytes, row-major, padded to `size` x `size`.
    pub fn to_bytes(&self, size: usize) -> Vec<u8> {
        let mut out = vec![0u8; size * size];
        for i in 0..self.n {
            for j in 0..self.n {
                out[i * size + j] = self.get(i, j) as u8;
            }
        }
        out
    }

    pub fn from_bytes(b: &[u8], size: usize, n: usize) -> Bits {
        let mut m = Bits::new(n);
        for i in 0..n {
            for j in 0..n {
                if b[i * size + j] != 0 {
                    m.set(i, j);
                }
            }
        }
        m
    }

    /// The boolean square: row i of the result is the OR of the rows j that row i has.
    pub fn square(&self) -> Bits {
        let mut r = Bits::new(self.n);
        for i in 0..self.n {
            for wi in 0..self.w {
                let mut word = self.rows[i * self.w + wi];
                while word != 0 {
                    let j = wi * 64 + word.trailing_zeros() as usize;
                    word &= word - 1;
                    for x in 0..self.w {
                        r.rows[i * self.w + x] |= self.rows[j * self.w + x];
                    }
                }
            }
        }
        r
    }
}

/// The closure as the matrix units compute it: `k` squarings of the reflexive adjacency (paths up to `2^k` long).
pub fn closure_squarings(g: &Cfg, k: usize) -> Bits {
    let mut m = Bits::reflexive(g);
    for _ in 0..k {
        m = m.square();
    }
    m
}

/// Squarings a graph of `n` blocks needs: `2^k >= n`.
pub fn squarings_for(n: usize) -> usize {
    (n.max(2) as f64).log2().ceil() as usize
}

/// The closure the way today's code walks graphs (`is_supertrait`, the liveness worklists): from every block, a
/// worklist over a visited set.
pub fn closure_walks(g: &Cfg) -> Bits {
    let mut m = Bits::new(g.n);
    let mut stack: Vec<u32> = Vec::with_capacity(g.n);
    for s in 0..g.n {
        m.set(s, s);
        stack.push(s as u32);
        while let Some(v) = stack.pop() {
            for &t in &g.succ[v as usize] {
                if !m.get(s, t as usize) {
                    m.set(s, t as usize);
                    stack.push(t);
                }
            }
        }
    }
    m
}

/// The closure by strongly connected components (Tarjan, iterative): components come out sinks first, and a
/// component's row is its members plus the OR of its successors' rows. O((n + m) n / 64).
pub fn closure_scc(g: &Cfg) -> Bits {
    let n = g.n;
    let mut m = Bits::new(n);
    let w = m.w;
    const UNSEEN: u32 = u32::MAX;
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0u32; n];
    let mut on = vec![false; n];
    let mut comp = vec![UNSEEN; n];
    let mut st: Vec<u32> = vec![];
    let mut call: Vec<(u32, u32)> = vec![];
    let mut next = 0u32;
    let mut ncomp = 0u32;
    let mut row = vec![0u64; w];
    for root in 0..n {
        if index[root] != UNSEEN {
            continue;
        }
        call.push((root as u32, 0));
        while let Some(&mut (v, ref mut ei)) = call.last_mut() {
            let vu = v as usize;
            if *ei == 0 && index[vu] == UNSEEN {
                index[vu] = next;
                low[vu] = next;
                next += 1;
                st.push(v);
                on[vu] = true;
            }
            if let Some(&t) = g.succ[vu].get(*ei as usize) {
                *ei += 1;
                let tu = t as usize;
                if index[tu] == UNSEEN {
                    call.push((t, 0));
                } else if on[tu] {
                    low[vu] = low[vu].min(index[tu]);
                }
                continue;
            }
            call.pop();
            if let Some(&(p, _)) = call.last() {
                low[p as usize] = low[p as usize].min(low[vu]);
            }
            if low[vu] == index[vu] {
                // A component: pop it, then its row (members, then every successor component's row, all done).
                let start = st.iter().rposition(|&x| x == v).unwrap();
                row.iter_mut().for_each(|x| *x = 0);
                for &x in &st[start..] {
                    comp[x as usize] = ncomp;
                    row[x as usize / 64] |= 1 << (x % 64);
                }
                for &x in &st[start..] {
                    for &t in &g.succ[x as usize] {
                        if comp[t as usize] != ncomp {
                            let r = &m.rows[t as usize * w..(t as usize + 1) * w];
                            for (a, b) in row.iter_mut().zip(r) {
                                *a |= b;
                            }
                        }
                    }
                }
                for &x in &st[start..] {
                    on[x as usize] = false;
                    m.rows[x as usize * w..(x as usize + 1) * w].copy_from_slice(&row);
                }
                st.truncate(start);
                ncomp += 1;
            }
        }
    }
    m
}

/// `k` boolean squarings of an `n` x `n` 0/1 byte matrix (the twin of the GPU's and the engine's closures).
pub fn square_bytes(r: &[u8], n: usize, k: usize) -> Vec<u8> {
    let mut m = Bits::from_bytes(r, n, n);
    for _ in 0..k {
        m = m.square();
    }
    m.to_bytes(n)
}
