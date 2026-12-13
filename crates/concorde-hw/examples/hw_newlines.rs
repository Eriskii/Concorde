//! NEON against today's code on a real compiler operation: the newline index of every std source file, as lowering's
//! `#[track_caller]` locations build it (`concorde-lower` `caller.rs`), and the line count the expander's `locate`
//! makes. One thread, std's sources, results compared. `cargo run --release -p concorde-hw --example hw_newlines`.

use concorde_hw::neon::{count_newlines_neon, count_newlines_scalar, newlines_neon, newlines_swar};
use concorde_hw::util::{median, std_sources, times};

fn main() {
    let (src, starts) = std_sources();
    let files: Vec<(usize, usize)> = starts.windows(2).map(|w| (w[0] as usize, w[1] as usize)).collect();
    let run = |f: fn(&[u8], u32, &mut Vec<u32>)| -> Vec<Vec<u32>> {
        files
            .iter()
            .map(|&(lo, hi)| {
                let mut v = vec![lo as u32];
                f(&src[lo..hi], lo as u32 + 1, &mut v);
                v
            })
            .collect()
    };
    let a = run(newlines_swar);
    let b = run(newlines_neon);
    assert!(a == b, "NEON newline index differs from today's");
    let lines: usize = a.iter().map(|v| v.len() - 1).sum();
    let ts = median(&times(11, || {
        std::hint::black_box(run(newlines_swar));
    }));
    let tn = median(&times(11, || {
        std::hint::black_box(run(newlines_neon));
    }));
    let mb = src.len() as f64 / 1e6;
    println!(
        "newline index of {} files, {mb:.1} MB, {lines} newlines: today's SWAR {:.2} ms ({:.1} GB/s), NEON {:.2} ms ({:.1} GB/s): {:.2}x",
        files.len(),
        ts * 1e3,
        mb / ts / 1e3,
        tn * 1e3,
        mb / tn / 1e3,
        ts / tn
    );
    let c1: Vec<usize> = files.iter().map(|&(lo, hi)| count_newlines_scalar(&src[lo..hi])).collect();
    let c2: Vec<usize> = files.iter().map(|&(lo, hi)| count_newlines_neon(&src[lo..hi])).collect();
    assert_eq!(c1, c2, "NEON newline count differs from today's");
    let s = median(&times(11, || {
        std::hint::black_box(files.iter().map(|&(lo, hi)| count_newlines_scalar(&src[lo..hi])).sum::<usize>());
    }));
    let n = median(&times(11, || {
        std::hint::black_box(files.iter().map(|&(lo, hi)| count_newlines_neon(&src[lo..hi])).sum::<usize>());
    }));
    println!(
        "newline count (the expander's locate): today's {:.2} ms ({:.1} GB/s), NEON {:.2} ms ({:.1} GB/s): {:.2}x",
        s * 1e3,
        mb / s / 1e3,
        n * 1e3,
        mb / n / 1e3,
        s / n
    );
}
