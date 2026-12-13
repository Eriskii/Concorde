//! Bitset dataflow on the Neural Engine (`concorde_hw::ane`, the in-memory MIL route): the functions of at most 8
//! blocks packed into tiles, `T` tiles a call.
//!
//! A tile holds `N / 8` functions: `S` (`N x N`, block-diagonal, function `g`'s 8 x 8 successor matrix at rows and
//! columns `8g..8g + 8`), `U` (`N x F`: uses) and `D` (`N x F`: definitions), fp16 0/1. A round is
//! `O = clip(S In, 0, 1)`, `In = max(U, O * (1 - D))`; `R` rounds from `In = U` (`flow::solve_jacobi`'s twin, exact:
//! counts are at most 8). The program's inputs are `S` (`[1, T, N, N]`), `U` and `D` (`[1, T, N, F]`), the output `In`
//! (`[1, T, N, F]`). Two ways to run the tiles: `batched`, one product over all `T` channels at once (a batched
//! matmul; `N = 8` is one function per channel, no wasted products), or every tile's slices through products of their
//! own. Fixed programs, no loops: a call is bounded by its program.
//!
//! The engine's layout: tensors packed from byte 0, each row (the last axis) on a 64-byte boundary (32 fp16), planes
//! one after another (`Program::attributes`). The program's inputs are bound in the order of their names
//! (`modelAttributes`' `kANEFModelInputSymbolsArrayKey`), so they are named `x0` (`S`), `x1` (`U`), `x2` (`D`).

use concorde_hw::ane::{Ane, Program, f16_of, mil_head, mil_tail};

use crate::flow::{Func, Problems};

pub const ONE: u16 = 0x3C00;

/// A tile program's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// Rows of a tile (8 per function).
    pub n: usize,
    /// Facts (columns).
    pub f: usize,
    /// Rounds.
    pub r: usize,
    /// Tiles a call.
    pub t: usize,
    /// One batched product over the tiles instead of a product per tile.
    pub batched: bool,
}

impl Shape {
    pub fn funcs_per_tile(&self) -> usize {
        self.n / 8
    }

    pub fn funcs_per_call(&self) -> usize {
        self.t * self.funcs_per_tile()
    }

    /// Row strides (fp16 elements) of `S` and of `U`, `D`, `In`.
    pub fn sn(&self) -> usize {
        self.n.max(32)
    }

    pub fn sf(&self) -> usize {
        self.f.max(32)
    }

    pub fn s_bytes(&self) -> usize {
        self.t * self.n * self.sn() * 2
    }

    pub fn uf_bytes(&self) -> usize {
        self.t * self.n * self.sf() * 2
    }

    /// Multiply-adds of one call (block-diagonal products counted in full).
    pub fn macs(&self) -> f64 {
        (self.t * self.r * self.n * self.n * self.f) as f64
    }
}

fn i32s(v: &[usize]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
}

/// One chain of `r` rounds on `s` (`ts`-typed), `u`, `d` (`tf`-typed); returns the last value's name.
fn rounds(b: &mut String, tag: &str, tf: &str, s: &str, u: &str, d: &str, r: usize) -> String {
    *b += &format!("        {tf} k{tag} = sub(x = one, y = {d})[name = string(\"k{tag}\")];\n");
    let mut cur = u.to_string();
    for i in 0..r {
        *b += &format!(
            "        {tf} p{tag}_{i} = matmul(transpose_x = tx, transpose_y = tx, x = {s}, y = {cur})[name = string(\"p{tag}_{i}\")];\n"
        );
        *b += &format!(
            "        {tf} c{tag}_{i} = clip(alpha = lo, beta = hi, x = p{tag}_{i})[name = string(\"c{tag}_{i}\")];\n"
        );
        *b += &format!("        {tf} m{tag}_{i} = mul(x = c{tag}_{i}, y = k{tag})[name = string(\"m{tag}_{i}\")];\n");
        *b += &format!("        {tf} i{tag}_{i} = maximum(x = {u}, y = m{tag}_{i})[name = string(\"i{tag}_{i}\")];\n");
        cur = format!("i{tag}_{i}");
    }
    cur
}

/// The MIL of a tile program.
pub fn mil(s: Shape) -> String {
    let (n, f, r, t) = (s.n, s.f, s.r, s.t);
    let mut b = String::new();
    b += "        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n";
    b += "        fp16 lo = const()[name = string(\"lo\"), val = fp16(0.0)];\n";
    b += "        fp16 hi = const()[name = string(\"hi\"), val = fp16(1.0)];\n";
    b += "        fp16 one = const()[name = string(\"one\"), val = fp16(1.0)];\n";
    let out = if s.batched {
        let tf = format!("tensor<fp16, [1, {t}, {n}, {f}]>");
        rounds(&mut b, "", &tf, "x0", "x1", "x2", r)
    } else {
        let tf = format!("tensor<fp16, [1, 1, {n}, {f}]>");
        let mut outs = vec![];
        for k in 0..t {
            let sl = |name: &str, src: &str, cols: usize| -> String {
                format!(
                    "        tensor<int32, [4]> {name}_b = const()[name = string(\"{name}_b\"), val = tensor<int32, [4]>([0, {k}, 0, 0])];\n\
                     \x20       tensor<int32, [4]> {name}_e = const()[name = string(\"{name}_e\"), val = tensor<int32, [4]>([{}])];\n\
                     \x20       tensor<fp16, [1, 1, {n}, {cols}]> {name} = slice_by_index(begin = {name}_b, end = {name}_e, x = {src})[name = string(\"{name}\")];\n",
                    i32s(&[1, k + 1, n, cols])
                )
            };
            b += &sl(&format!("s{k}"), "x0", n);
            b += &sl(&format!("u{k}"), "x1", f);
            b += &sl(&format!("d{k}"), "x2", f);
            outs.push(rounds(&mut b, &k.to_string(), &tf, &format!("s{k}"), &format!("u{k}"), &format!("d{k}"), r));
        }
        if t == 1 {
            outs.pop().unwrap()
        } else {
            b += "        int32 ax = const()[name = string(\"ax\"), val = int32(1)];\n";
            b += "        bool il = const()[name = string(\"il\"), val = bool(false)];\n";
            b += &format!(
                "        tensor<fp16, [1, {t}, {n}, {f}]> cat = concat(axis = ax, interleave = il, values = ({}))[name = string(\"cat\")];\n",
                outs.join(", ")
            );
            "cat".to_string()
        }
    };
    b += &format!("        tensor<fp16, [1, {t}, {n}, {f}]> y = identity(x = {out})[name = string(\"y\")];\n");
    let params = format!(
        "tensor<fp16, [1, {t}, {n}, {n}]> x0, tensor<fp16, [1, {t}, {n}, {f}]> x1, tensor<fp16, [1, {t}, {n}, {f}]> x2"
    );
    format!("{}{}{}", mil_head(&params), b, mil_tail("y"))
}

pub fn compile(ane: &Ane, s: Shape) -> Result<Program, String> {
    Program::compile(ane, &mil(s), &[], &[s.s_bytes(), s.uf_bytes(), s.uf_bytes()], &[s.uf_bytes()])
}

/// Writes the functions `fs` (each at most 8 blocks, at most `s.f` facts) into the program's inputs, tile after tile
/// (`fs.len() <= s.funcs_per_call()`): the dense way, every cell written (fp16 0 or 1).
pub fn pack_dense(p: &Problems, fs: &[&Func], s: Shape, sb: &mut [u16], ub: &mut [u16], db: &mut [u16]) {
    sb.fill(0);
    ub.fill(0);
    db.fill(0);
    pack_sparse(p, fs, s, sb, ub, db);
}

/// The same into zeroed inputs, writing only the ones (what a producer that owns the layout does).
pub fn pack_sparse(p: &Problems, fs: &[&Func], s: Shape, sb: &mut [u16], ub: &mut [u16], db: &mut [u16]) {
    let (n, sn, sf) = (s.n, s.sn(), s.sf());
    let per = s.funcs_per_tile();
    for (gi, func) in fs.iter().enumerate() {
        let (tile, g) = (gi / per, gi % per);
        debug_assert!(func.nb <= 8 && func.w == 1 && (func.facts as usize) <= s.f);
        for i in 0..func.nb as usize {
            let row = tile * n + 8 * g + i;
            for &j in p.succ_of(func, i) {
                sb[row * sn + 8 * g + j as usize] = ONE;
            }
            let at = func.word0 as usize + i;
            let (mut u, mut d) = (p.uses[at], p.defs[at]);
            let base = row * sf;
            while u != 0 {
                ub[base + u.trailing_zeros() as usize] = ONE;
                u &= u - 1;
            }
            while d != 0 {
                db[base + d.trailing_zeros() as usize] = ONE;
                d &= d - 1;
            }
        }
    }
}

/// Reads the live-in bits of `fs` back from the output (fp16 cells), into `live`.
pub fn unpack(fs: &[&Func], s: Shape, out: &[u16], live: &mut [u64]) {
    let (n, f, sf) = (s.n, s.f, s.sf());
    let per = s.funcs_per_tile();
    for (gi, func) in fs.iter().enumerate() {
        let (tile, g) = (gi / per, gi % per);
        for i in 0..func.nb as usize {
            let base = (tile * n + 8 * g + i) * sf;
            let mut bits = 0u64;
            for (c, &v) in out[base..base + f.min(64)].iter().enumerate() {
                if v != 0 {
                    bits |= 1 << c;
                }
            }
            live[func.word0 as usize + i] = bits;
        }
    }
}

/// The calling thread's CPU time (ns).
pub fn thread_cpu_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: plain system call.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// A tiny check of the fp16 constants the packing writes.
pub fn one_is_one() -> bool {
    f16_of(1.0) == ONE
}
