//! Lossless GPU compression against a bandwidth-bound pass: `CONCORDE_GPU_MAX_MS=100 cargo run --release -p
//! concorde-exotic --example exotic_tex -- [tiny | run [MB]]`.
//!
//! Columns of real std data (from one load of the std graph: identifier offsets, monotone; identifier lengths, small
//! integers in u32 words; header node depths), a random column and a zero column, each repeated to the size asked
//! (default 128 MB, beyond the SLC), streamed once by a compute kernel from a buffer, an uncompressed private texture
//! and a compressed one (filled by a blit, or by a kernel). Every fold is compared with the CPU twin.

use concorde_exotic::tex::{Tex, fold_twin};
use concorde_hw::util::{Rng, median};
use objc2_metal::MTLResource;

const W: usize = 8192;
const K: usize = 64;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let tex = Tex::new().expect("GPU");
    match args.first().map(|s| s.as_str()).unwrap_or("tiny") {
        "tiny" => {
            let (w, h) = (64usize, 64usize);
            let mut rng = Rng(3);
            let data: Vec<u32> = (0..w * h).map(|_| rng.below(1000) as u32).collect();
            run_one(&tex, "tiny", &data, w, h, 8, 1);
        }
        "run" => {
            let mb: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(128);
            let words = (mb << 20) / 4;
            let h = (words / W) / K * K;
            let n = W * h;
            let std = concorde_silicon::stddata::load(12).expect("std load");
            let rep = |col: &[u32], monotone: bool| -> Vec<u32> {
                let mut out = Vec::with_capacity(n);
                let mut base = 0u32;
                while out.len() < n {
                    let room = n - out.len();
                    out.extend(col.iter().take(room).map(|&x| if monotone { x.wrapping_add(base) } else { x }));
                    base = base.wrapping_add(col.last().copied().unwrap_or(0));
                }
                out
            };
            let offsets: Vec<u32> = std.idents.iter().map(|x| x.0).collect();
            let lens: Vec<u32> = std.idents.iter().map(|x| x.1).collect();
            let depths: Vec<u32> = std.nodes.iter().map(|x| x.depth).collect();
            let mut rng = Rng(9);
            let cols: Vec<(&str, Vec<u32>)> = vec![
                ("identifier offsets (std)", rep(&offsets, true)),
                ("identifier lengths (std)", rep(&lens, false)),
                ("header node depths (std)", rep(&depths, false)),
                ("random words", (0..n).map(|_| rng.next_u64() as u32).collect()),
                ("zeros", vec![0u32; n]),
            ];
            println!(
                "{} MB per column ({W} x {h} words), folds of {K} words a thread; GPU ms of each pass, median of 11 interleaved (GB/s of the column)",
                (n * 4) >> 20
            );
            for (name, data) in &cols {
                run_one(&tex, name, data, W, h, K, 11);
            }
        }
        other => panic!("unknown probe {other}"),
    }
}

fn run_one(tex: &Tex, name: &str, data: &[u32], w: usize, h: usize, k: usize, runs: usize) {
    let want = fold_twin(data, w, h, k);
    let buf = tex.upload(data).expect("upload");
    let plain = tex.texture(w, h, false, false).expect("texture");
    let packed = tex.texture(w, h, true, false).expect("texture");
    let written = tex.texture(w, h, true, true).expect("texture");
    let blit_plain = tex.fill_blit(&buf, &plain, w, h).expect("blit");
    let blit_packed = tex.fill_blit(&buf, &packed, w, h).expect("blit");
    let kern = tex.fill_kernel(&buf, &written, w, h).expect("kernel fill");
    let bytes = (w * h * 4) as f64;
    let mut line = format!("{name:>26}:");
    let variants = [
        ("buffer", None),
        ("texture", Some(&plain)),
        ("compressed", Some(&packed)),
        ("kernel-written", Some(&written)),
    ];
    // Interleaved: run r reads every variant once, so drift from other GPU users hits them alike.
    let mut ms = vec![vec![]; variants.len()];
    let mut same = vec![true; variants.len()];
    for _ in 0..runs {
        for (v, &(_, t)) in variants.iter().enumerate() {
            let (m, got) = tex.read(if t.is_none() { Some(&buf) } else { None }, t, w, h, k).expect("read");
            same[v] &= got == want;
            ms[v].push(m);
        }
    }
    for (v, &(label, _)) in variants.iter().enumerate() {
        let m = median(&ms[v]);
        line += &format!(" {label} {m:.3} ms ({:.0} GB/s{})", bytes / m / 1e6, if same[v] { "" } else { ", DIFFERS" });
    }
    // The column narrowed to bytes, when its values fit: GB/s of the u32 column it stands for.
    if data.iter().all(|&x| x < 256) {
        let narrow: Vec<u8> = data.iter().map(|&x| x as u8).collect();
        let b8 = tex.upload8(&narrow).expect("upload");
        let mut m8 = vec![];
        let mut ok = true;
        for _ in 0..runs {
            let (m, got) = tex.read8(&b8, w, h, k).expect("read8");
            ok &= got == want;
            m8.push(m);
        }
        let m = median(&m8);
        line += &format!(
            " | as u8: {m:.3} ms ({:.0} GB/s of u32 values{})",
            bytes / m / 1e6,
            if ok { "" } else { ", DIFFERS" }
        );
    }
    println!("{line}");
    println!(
        "{:>26}  fills: blit to plain {blit_plain:.3} ms, blit to compressed {blit_packed:.3} ms, kernel to compressed {kern:.3} ms; allocated {} / {} / {} MB",
        "",
        plain.allocatedSize() >> 20,
        packed.allocatedSize() >> 20,
        written.allocatedSize() >> 20
    );
}
