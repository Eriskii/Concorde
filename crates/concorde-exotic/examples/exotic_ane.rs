//! Bitset dataflow (slot liveness) on the Neural Engine: `cargo run --release -p concorde-exotic --example exotic_ane --
//! [shapes | attrs B M K N | tile N F R T batched|slices MODULE.dump | all N R T batched|slices MODULE.dump |
//! loop SECONDS N R T MODULE.dump]`.
//!
//! - `shapes`: which batched products compile (`[1, B, 8, 8] x [1, B, 8, 32]` and friends), checked against the CPU;
//! - `tile`: one tile program on the first functions of the real data, against the twin, with the call's wall time,
//!   the calling thread's CPU time and `aned`'s;
//! - `all`: every function of at most 8 blocks and 64 facts through the tile programs (`F` = 32 or 64 by facts), packed,
//!   run and read back, against the CPU's fixed point.
//!
//! The engine runs fixed programs (no loops); every result is compared with the CPU before it is timed.

use concorde_exotic::ane::{Shape, compile, pack_dense, pack_sparse, thread_cpu_ns, unpack};
use concorde_exotic::flow::{Func, Ops, Problems, build, solve_all, solve_jacobi};
use concorde_hw::ane::{Ane, Program, f16_of, f32_of, mil_head, mil_tail};
use concorde_hw::util::{Rng, median};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ane = Ane::open().expect("the Neural Engine framework");
    let num = |i: usize, d: usize| args.get(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    match args.first().map(|s| s.as_str()).unwrap_or("shapes") {
        "shapes" => shapes(&ane),
        "attrs" => {
            let (b, m, k, n) = (num(1, 2), num(2, 32), num(3, 32), num(4, 32));
            let mil = format!(
                "{}        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n        tensor<fp16, [1, {b}, {m}, {n}]> y = matmul(transpose_x = tx, transpose_y = tx, x = x0, y = x1)[name = string(\"y\")];\n{}",
                mil_head(&format!("tensor<fp16, [1, {b}, {m}, {k}]> x0, tensor<fp16, [1, {b}, {k}, {n}]> x1")),
                mil_tail("y")
            );
            let p = Program::compile(&ane, &mil, &[], &[1 << 20, 1 << 20], &[1 << 20]).expect("compile");
            println!("{}", p.attributes());
        }
        "tile" => {
            let batched = args.get(5).map(|s| s.as_str()) == Some("batched");
            let s = Shape { n: num(1, 128), f: num(2, 32), r: num(3, 8), t: num(4, 1), batched };
            let p = problems(args.get(6).expect("MODULE.dump"));
            tile(&ane, &p, s);
        }
        "all" => {
            let (n, r, t) = (num(1, 256), num(2, 8), num(3, 4));
            let batched = args.get(4).map(|s| s.as_str()) == Some("batched");
            let p = problems(args.get(5).expect("MODULE.dump"));
            all(&ane, &p, n, r, t, batched);
        }
        "loop" => {
            let (secs, n, r, t) = (num(1, 60), num(2, 64), num(3, 8), num(4, 256));
            let p = problems(args.get(5).expect("MODULE.dump"));
            run_loop(&ane, &p, secs as f64, n, r, t);
        }
        other => panic!("unknown probe {other}"),
    }
}

fn problems(path: &str) -> Problems {
    build(&Ops::load(std::path::Path::new(path)).expect("dump"))
}

/// `aned`'s CPU time so far (seconds), from `ps` (0 if not found).
fn aned_cpu_s() -> f64 {
    let out = std::process::Command::new("/bin/ps").args(["-axo", "time,comm"]).output();
    let Ok(out) = out else { return 0.0 };
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let line = line.trim();
        if line.ends_with("/aned") {
            let t = line.split_whitespace().next().unwrap_or("0:0");
            let (m, s) = t.split_once(':').unwrap_or(("0", t));
            return m.parse::<f64>().unwrap_or(0.0) * 60.0 + s.parse::<f64>().unwrap_or(0.0);
        }
    }
    0.0
}

fn to_f16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16_of(x).to_le_bytes()).collect()
}

fn from_f16(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>().0.iter().map(|c| f32_of(u16::from_le_bytes([c[0], c[1]]))).collect()
}

/// Batched products: x `[1, B, M, K]` times y `[1, B, K, N]` (rows padded to 64 bytes when narrower), against the CPU.
fn shapes(ane: &Ane) {
    for (b, m, k, n) in
        [(2usize, 8usize, 8usize, 32usize), (64, 8, 8, 32), (2, 32, 32, 32), (4, 128, 128, 64), (16, 64, 64, 32)]
    {
        let mil = format!(
            "{}        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n        tensor<fp16, [1, {b}, {m}, {n}]> y = matmul(transpose_x = tx, transpose_y = tx, x = x0, y = x1)[name = string(\"y\")];\n{}",
            mil_head(&format!("tensor<fp16, [1, {b}, {m}, {k}]> x0, tensor<fp16, [1, {b}, {k}, {n}]> x1")),
            mil_tail("y")
        );
        let row = |c: usize| c.max(32);
        let (xb, wb, yb) = (b * m * row(k) * 2, b * k * row(n) * 2, b * m * row(n) * 2);
        let t = Instant::now();
        match Program::compile(ane, &mil, &[], &[xb, wb], &[yb]) {
            Err(e) => println!("[1,{b},{m},{k}] x [1,{b},{k},{n}]: {e}"),
            Ok(p) => {
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let mut rng = Rng(5);
                let x: Vec<f32> =
                    (0..b * m * row(k)).map(|i| if i % row(k) < k { rng.below(2) as f32 } else { 0.0 }).collect();
                let w: Vec<f32> =
                    (0..b * k * row(n)).map(|i| if i % row(n) < n { rng.below(2) as f32 } else { 0.0 }).collect();
                p.inputs[0].write(&to_f16(&x));
                p.inputs[1].write(&to_f16(&w));
                let ok = p.eval();
                let mut out = vec![0u8; yb];
                p.outputs[0].read(&mut out);
                let y = from_f16(&out);
                let mut bad = 0;
                for bi in 0..b {
                    for i in 0..m {
                        for j in 0..n {
                            let want: f32 =
                                (0..k).map(|q| x[(bi * m + i) * row(k) + q] * w[(bi * k + q) * row(n) + j]).sum();
                            bad += (y[(bi * m + i) * row(n) + j] != want) as usize;
                        }
                    }
                }
                let ts: Vec<f64> = (0..50)
                    .map(|_| {
                        let t = Instant::now();
                        p.eval().expect("eval");
                        t.elapsed().as_secs_f64() * 1e6
                    })
                    .collect();
                println!(
                    "[1,{b},{m},{k}] x [1,{b},{k},{n}]: compiled in {ms:.0} ms; eval {ok:?}; {bad} of {} differ; {:.0} us a call",
                    b * m * n,
                    median(&ts)
                );
            }
        }
    }
}

/// The functions of at most 8 blocks whose facts fit `f` (and not `f / 2` when `f > 32`), in function order.
fn small_set(p: &Problems, f: usize) -> Vec<&Func> {
    p.funcs
        .iter()
        .filter(|x| x.nb <= 8 && x.w == 1 && (x.facts as usize) <= f && (f == 32 || x.facts as usize > f / 2))
        .collect()
}

/// The program's input surfaces as fp16 words. They are IOSurface memory, not owned by `prog`: the CPU writes them only
/// between calls.
#[allow(clippy::mut_from_ref)]
fn surfaces(prog: &Program) -> (&mut [u16], &mut [u16], &mut [u16]) {
    let s = |i: usize| -> &mut [u16] {
        let sf = &prog.inputs[i];
        // SAFETY: the surface is at least `bytes` long and nothing runs on it while the CPU writes.
        unsafe { std::slice::from_raw_parts_mut(sf.base() as *mut u16, sf.bytes / 2) }
    };
    (s(0), s(1), s(2))
}

fn output(prog: &Program) -> &[u16] {
    let o = &prog.outputs[0];
    // SAFETY: as above, read after the call returned.
    unsafe { std::slice::from_raw_parts(o.base() as *const u16, o.bytes / 2) }
}

fn tile(ane: &Ane, p: &Problems, s: Shape) {
    let t = Instant::now();
    let prog = compile(ane, s).expect("compile");
    println!(
        "tile N={} F={} R={} T={} {}: compile {:.1} ms{} load {:.1} ms ({:.0} ms in all)",
        s.n,
        s.f,
        s.r,
        s.t,
        if s.batched { "batched" } else { "slices" },
        prog.prep.compile_ms,
        if prog.prep.cached { " (aned had it)" } else { "" },
        prog.prep.load_ms,
        t.elapsed().as_secs_f64() * 1e3
    );
    let fs: Vec<&Func> = small_set(p, s.f).into_iter().take(s.funcs_per_call()).collect();
    let (sb, ub, db) = surfaces(&prog);
    pack_dense(p, &fs, s, sb, ub, db);
    prog.eval().expect("eval");
    let mut got = vec![0u64; p.words()];
    unpack(&fs, s, output(&prog), &mut got);
    let mut want = vec![0u64; p.words()];
    let bad = fs
        .iter()
        .filter(|f| {
            solve_jacobi(p, f, &mut want, s.r as u32);
            let r = f.word0 as usize..(f.word0 + f.nb) as usize;
            got[r.clone()] != want[r]
        })
        .count();
    let a0 = aned_cpu_s();
    let (mut wall, mut cpu) = (vec![], vec![]);
    for _ in 0..200 {
        let (t, c) = (Instant::now(), thread_cpu_ns());
        prog.eval().expect("eval");
        cpu.push((thread_cpu_ns() - c) as f64 / 1e3);
        wall.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let aned_us = (aned_cpu_s() - a0) * 1e6 / 200.0;
    println!(
        "  {} functions, {bad} differ from the twin; a call: wall {:.0} us (median of 200), our thread's CPU {:.0} us, aned's {aned_us:.0} us; {:.2} T multiply-adds/s counted in full",
        fs.len(),
        median(&wall),
        median(&cpu),
        s.macs() / median(&wall) / 1e6
    );
}

/// Every function of the matrix units' set through tile programs: `F` = 32 for at most 32 facts, 64 above.
fn all(ane: &Ane, p: &Problems, n: usize, r: usize, t: usize, batched: bool) {
    let mut want = vec![0u64; p.words()];
    solve_all(p, &mut want);
    let mut got = vec![0u64; p.words()];
    let (mut eval_ms, mut pack_ms, mut zero_ms, mut unpack_ms, mut thread_ms, mut calls) = (0.0, 0.0, 0.0, 0.0, 0.0, 0);
    let mut total = 0;
    let a0 = aned_cpu_s();
    let wall = Instant::now();
    for f in [32usize, 64] {
        let s = Shape { n, f, r, t, batched };
        let prog = compile(ane, s).expect("compile");
        println!(
            "  program N={n} F={f} R={r} T={t} batched={batched}: compile {:.0} ms{}, load {:.1} ms",
            prog.prep.compile_ms,
            if prog.prep.cached { " (aned had it)" } else { "" },
            prog.prep.load_ms
        );
        let fs = small_set(p, f);
        total += fs.len();
        let (sb, ub, db) = surfaces(&prog);
        for chunk in fs.chunks(s.funcs_per_call()) {
            let t0 = Instant::now();
            sb.fill(0);
            ub.fill(0);
            db.fill(0);
            let t1 = Instant::now();
            pack_sparse(p, chunk, s, sb, ub, db);
            let t2 = Instant::now();
            let c = thread_cpu_ns();
            prog.eval().expect("eval");
            thread_ms += (thread_cpu_ns() - c) as f64 / 1e6;
            let t3 = Instant::now();
            unpack(chunk, s, output(&prog), &mut got);
            let t4 = Instant::now();
            zero_ms += (t1 - t0).as_secs_f64() * 1e3;
            pack_ms += (t2 - t1).as_secs_f64() * 1e3;
            eval_ms += (t3 - t2).as_secs_f64() * 1e3;
            unpack_ms += (t4 - t3).as_secs_f64() * 1e3;
            calls += 1;
        }
    }
    let wall_ms = wall.elapsed().as_secs_f64() * 1e3;
    let aned_ms = (aned_cpu_s() - a0) * 1e3;
    let bad = p
        .funcs
        .iter()
        .filter(|x| x.nb <= 8 && x.w == 1)
        .filter(|f| {
            let rg = f.word0 as usize..(f.word0 + f.nb) as usize;
            got[rg.clone()] != want[rg]
        })
        .count();
    println!(
        "all: {total} functions in {calls} calls; engine calls {eval_ms:.1} ms of wall (our thread's CPU in them {thread_ms:.1} ms, aned's {aned_ms:.0} ms over the run); zeroing {zero_ms:.1} ms, packing the ones {pack_ms:.1} ms, reading back {unpack_ms:.1} ms (one thread); {wall_ms:.0} ms in all with the compiles; {bad} functions differ from the CPU"
    );
}

/// The whole pipeline of `all` (zero, pack, call, read back; batched tiles) over and over for `secs` seconds: the
/// engine kept busy beside a build (`tools/overlap.py`). Prints the passes made and the engine's share of the wall.
fn run_loop(ane: &Ane, p: &Problems, secs: f64, n: usize, r: usize, t: usize) {
    let progs: Vec<(Shape, Program)> = [32usize, 64]
        .iter()
        .map(|&f| {
            let s = Shape { n, f, r, t, batched: true };
            (s, compile(ane, s).expect("compile"))
        })
        .collect();
    let mut got = vec![0u64; p.words()];
    let start = Instant::now();
    let (mut passes, mut eval_s) = (0usize, 0.0);
    println!("ready");
    while start.elapsed().as_secs_f64() < secs {
        for (s, prog) in &progs {
            let fs = small_set(p, s.f);
            let (sb, ub, db) = surfaces(prog);
            for chunk in fs.chunks(s.funcs_per_call()) {
                sb.fill(0);
                ub.fill(0);
                db.fill(0);
                pack_sparse(p, chunk, *s, sb, ub, db);
                let t0 = Instant::now();
                prog.eval().expect("eval");
                eval_s += t0.elapsed().as_secs_f64();
                unpack(chunk, *s, output(prog), &mut got);
            }
        }
        passes += 1;
    }
    let wall = start.elapsed().as_secs_f64();
    println!(
        "loop: {passes} passes over the set in {wall:.1} s ({:.1} ms a pass), engine calls {:.0}% of the wall",
        wall * 1e3 / passes as f64,
        100.0 * eval_s / wall
    );
}
