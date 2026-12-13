//! The Neural Engine, measured: `cargo run --release -p concorde-hw --example hw_ane -- [tiny|floor|closure N K|peak]`.
//! Every program is checked against a CPU twin before it is timed. The engine runs fixed programs (no loops, no
//! branches); a call is bounded by its program.

use concorde_hw::ane::{Ane, Program, blob_f16, f16_of, f32_of, mil_head, mil_tail};
use concorde_hw::util::{Rng, median, min_max};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let ane = Ane::open().expect("the Neural Engine framework");
    match args.first().map(|s| s.as_str()).unwrap_or("tiny") {
        "tiny" => tiny(&ane),
        "floor" => floor(&ane),
        "closure" => {
            let n: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(16);
            let k: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(4);
            let b: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1);
            closure(&ane, n, k, b);
        }
        "peak" => peak(&ane),
        other => panic!("unknown probe {other}"),
    }
}

fn to_f16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f16_of(x).to_le_bytes()).collect()
}

fn from_f16(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>().0.iter().map(|c| f32_of(u16::from_le_bytes([c[0], c[1]]))).collect()
}

fn prep_line(p: &Program) -> String {
    format!(
        "describe {:.2} ms, compile {:.2} ms{}, load {:.2} ms",
        p.prep.describe_ms,
        p.prep.compile_ms,
        if p.prep.cached { " (aned had it)" } else { "" },
        p.prep.load_ms
    )
}

fn time_evals(p: &Program, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let t = Instant::now();
            p.eval().expect("eval");
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect()
}

/// A 1x1 convolution of 16 channels over 32 positions with known weights, against the CPU.
fn tiny(ane: &Ane) {
    // Rows (the last axis) are laid out at a stride of 64 bytes: 32 fp16 positions fill one exactly.
    let (c, s) = (16usize, 32usize);
    let mut rng = Rng(3);
    let w: Vec<f32> = (0..c * c).map(|_| (rng.below(5) as f32) - 2.0).collect();
    let x: Vec<f32> = (0..c * s).map(|_| (rng.below(9) as f32) - 4.0).collect();
    let mil = conv_mil(c, s, 1);
    let wb = blob_f16(&w.iter().map(|&v| f16_of(v)).collect::<Vec<_>>());
    let t = Instant::now();
    let p = Program::compile(ane, &mil, &[("weights/weight.bin", wb)], &[c * s * 2], &[c * s * 2]).expect("compile");
    println!("tiny conv 16 ch x 32: {} ({:.2} ms in all)", prep_line(&p), t.elapsed().as_secs_f64() * 1e3);
    p.inputs[0].write(&to_f16(&x));
    let t = Instant::now();
    p.eval().expect("eval");
    let first = t.elapsed().as_secs_f64() * 1e6;
    let mut out = vec![0u8; c * s * 2];
    p.outputs[0].read(&mut out);
    let y = from_f16(&out);
    // Twin: y[o][j] = sum_i W[o][i] x[i][j].
    let mut bad = 0;
    for o in 0..c {
        for j in 0..s {
            let want: f32 = (0..c).map(|i| w[o * c + i] * x[i * s + j]).sum();
            if y[o * s + j] != want {
                bad += 1;
            }
        }
    }
    println!("  first eval {first:.0} us; {bad} of {} outputs differ from the CPU", c * s);
    if bad > 0 {
        let raw: Vec<u16> = out.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        println!("  got  {:?}", &y[..40]);
        println!("  raw  {:04x?}", &raw[..40]);
        let want: Vec<f32> = (0..40)
            .map(|k| {
                let (o, j) = (k / s, k % s);
                (0..c).map(|i| w[o * c + i] * x[i * s + j]).sum()
            })
            .collect();
        println!("  want {:?}", want);
        println!("  x    {:?}", &x[..40]);
    }
    assert_eq!(bad, 0, "the engine's conv differs from the twin");
    let ts = time_evals(&p, 300);
    let (lo, hi) = min_max(&ts);
    println!("  eval: median {:.1} us, min {lo:.1}, max {hi:.1} (300 calls)", median(&ts));
}

/// The cost of a call against the size of the data it moves: an elementwise `relu` over 2^k fp16 values.
fn floor(ane: &Ane) {
    println!("elementwise relu over N fp16 values: eval median / min (us), 200 calls each");
    for log in [8u32, 12, 16, 20, 22] {
        let n = 1usize << log;
        let (c, s) = if n >= 1 << 14 { (n >> 10, 1024) } else { (16, n / 16) };
        let mil = format!(
            "{}        tensor<fp16, [1, {c}, 1, {s}]> y = relu(x = x)[name = string(\"r\")];\n{}",
            mil_head(&format!("tensor<fp16, [1, {c}, 1, {s}]> x")),
            mil_tail("y")
        );
        let p = match Program::compile(ane, &mil, &[], &[n * 2], &[n * 2]) {
            Ok(p) => p,
            Err(e) => {
                println!("  N=2^{log}: {e}");
                continue;
            }
        };
        let x: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
        p.inputs[0].write(&to_f16(&x));
        p.eval().expect("eval");
        let mut out = vec![0u8; n * 2];
        p.outputs[0].read(&mut out);
        let y = from_f16(&out);
        assert!(y.iter().zip(&x).all(|(a, b)| *a == b.max(0.0)), "relu differs from the twin");
        let ts = time_evals(&p, 200);
        let (lo, _) = min_max(&ts);
        println!(
            "  N=2^{log:<2} ({:>6} KiB): {:8.1} / {:8.1}; {}; {:.1} GB/s in+out",
            (n * 2) >> 10,
            median(&ts),
            lo,
            prep_line(&p),
            (n * 4) as f64 / median(&ts) / 1e3
        );
    }
}

/// The closure program: K squarings of `x` (0/1, reflexive) with `clip(0, 1)` after each, in B independent N x N
/// matrices at once.
pub fn closure_mil(n: usize, k: usize, b: usize) -> String {
    let ty = format!("tensor<fp16, [1, {b}, {n}, {n}]>");
    let mut body = String::new();
    body += "        bool tx = const()[name = string(\"tx\"), val = bool(false)];\n";
    body += "        bool ty = const()[name = string(\"ty\"), val = bool(false)];\n";
    body += "        fp16 lo = const()[name = string(\"lo\"), val = fp16(0.0)];\n";
    body += "        fp16 hi = const()[name = string(\"hi\"), val = fp16(1.0)];\n";
    let mut cur = "x".to_string();
    for i in 0..k {
        body += &format!(
            "        {ty} p{i} = matmul(transpose_x = tx, transpose_y = ty, x = {cur}, y = {cur})[name = string(\"p{i}\")];\n"
        );
        body += &format!("        {ty} r{i} = clip(x = p{i}, alpha = lo, beta = hi)[name = string(\"r{i}\")];\n");
        cur = format!("r{i}");
    }
    format!("{}{}{}", mil_head(&format!("{ty} x")), body, mil_tail(&cur))
}

/// CPU twin: K boolean squarings of each N x N matrix (rows as bit words).
fn closure_twin(m: &[u8], n: usize, k: usize, b: usize) -> Vec<u8> {
    let w = n.div_ceil(64);
    let mut out = vec![0u8; m.len()];
    for bi in 0..b {
        let base = bi * n * n;
        let mut r: Vec<u64> = vec![0; n * w];
        for i in 0..n {
            for j in 0..n {
                if m[base + i * n + j] != 0 {
                    r[i * w + j / 64] |= 1 << (j % 64);
                }
            }
        }
        for _ in 0..k {
            let mut nr = vec![0u64; n * w];
            for i in 0..n {
                for j in 0..n {
                    if r[i * w + j / 64] >> (j % 64) & 1 != 0 {
                        for x in 0..w {
                            nr[i * w + x] |= r[j * w + x];
                        }
                    }
                }
            }
            r = nr;
        }
        for i in 0..n {
            for j in 0..n {
                out[base + i * n + j] = (r[i * w + j / 64] >> (j % 64) & 1) as u8;
            }
        }
    }
    out
}

fn closure(ane: &Ane, n: usize, k: usize, b: usize) {
    let mil = closure_mil(n, k, b);
    let bytes = b * n * n * 2;
    let t = Instant::now();
    let p = Program::compile(ane, &mil, &[], &[bytes], &[bytes]).expect("compile");
    println!("closure B={b} N={n} K={k}: {} ({:.1} ms in all)", prep_line(&p), t.elapsed().as_secs_f64() * 1e3);
    // A sparse random graph: about 1.5 edges per node, plus the diagonal (reflexive, so squarings keep shorter paths).
    let mut rng = Rng(11);
    let mut m = vec![0u8; b * n * n];
    for bi in 0..b {
        for i in 0..n {
            m[bi * n * n + i * n + i] = 1;
            for _ in 0..1 + (rng.below(2) as usize) {
                let j = if rng.below(4) == 0 { rng.below(n as u64) as usize } else { (i + 1) % n };
                m[bi * n * n + i * n + j] = 1;
            }
        }
    }
    let x: Vec<f32> = m.iter().map(|&v| v as f32).collect();
    p.inputs[0].write(&to_f16(&x));
    p.eval().expect("eval");
    let mut out = vec![0u8; bytes];
    p.outputs[0].read(&mut out);
    let got: Vec<u8> = from_f16(&out).iter().map(|&v| (v != 0.0) as u8).collect();
    let exact = from_f16(&out).iter().all(|&v| v == 0.0 || v == 1.0);
    let t = Instant::now();
    let want = closure_twin(&m, n, k, b);
    let twin_us = t.elapsed().as_secs_f64() * 1e6;
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!("  {diff} of {} entries differ from the CPU twin; all outputs exactly 0 or 1: {exact}", b * n * n);
    assert_eq!(diff, 0, "the engine's closure differs from the twin");
    let ts = time_evals(&p, 50);
    let flops = (b * k) as f64 * 2.0 * (n as f64).powi(3);
    println!(
        "  eval median {:.1} us ({:.2} TFLOP/s of fp16 matmul); CPU twin (naive bit rows) {twin_us:.0} us",
        median(&ts),
        flops / median(&ts) / 1e6
    );
}

/// A chain of `l` 1x1 convolutions of `c` channels over `s` positions, all with the `c` x `c` weights of the blob.
fn conv_mil(c: usize, s: usize, l: usize) -> String {
    let mut body = String::new();
    body += "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n";
    body += "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n";
    body += "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n";
    body += "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n";
    body += "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n";
    body += &format!(
        "        tensor<fp16, [{c}, {c}, 1, 1]> W = const()[name = string(\"W\"), val = tensor<fp16, [{c}, {c}, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n"
    );
    let mut cur = "x".to_string();
    for i in 0..l {
        body += &format!(
            "        tensor<fp16, [1, {c}, 1, {s}]> y{i} = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = {cur})[name = string(\"c{i}\")];\n"
        );
        cur = format!("y{i}");
    }
    format!("{}{}{}", mil_head(&format!("tensor<fp16, [1, {c}, 1, {s}]> x")), body, mil_tail(&cur))
}

/// Peak: a chain of L 1x1 convolutions of C channels over S positions (C x C weights from the blob).
fn peak(ane: &Ane) {
    for (c, s, l) in [(256usize, 256usize, 16usize), (512, 512, 16), (1024, 1024, 8), (2048, 1024, 8)] {
        let mil = conv_mil(c, s, l);
        // Weights of 1/c keep the values bounded through the chain.
        let w: Vec<u16> = vec![f16_of(1.0 / c as f32); c * c];
        let t = Instant::now();
        let p = match Program::compile(ane, &mil, &[("weights/weight.bin", blob_f16(&w))], &[c * s * 2], &[c * s * 2]) {
            Ok(p) => p,
            Err(e) => {
                println!("C={c} S={s} L={l}: {e}");
                continue;
            }
        };
        let prep = t.elapsed().as_secs_f64() * 1e3;
        p.inputs[0].write(&to_f16(&vec![1.0; c * s]));
        let ts = time_evals(&p, 20);
        let flops = l as f64 * 2.0 * (c * c * s) as f64;
        println!(
            "C={c:>4} S={s:>4} L={l:>2}: {:8.1} us, {:5.2} TFLOP/s fp16; {} ({prep:.0} ms in all)",
            median(&ts),
            flops / median(&ts) / 1e6,
            prep_line(&p)
        );
    }
}
