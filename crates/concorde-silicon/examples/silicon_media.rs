//! The media engines on compiler data (docs/SILICON.md, unit 6): the motion estimator as a block-matching engine
//! (does it find 16x16 blocks of source text that moved, how far it looks, how fast, at what start latency, beside
//! CPU work), and the HEVC and ProRes engines as compressors of compiler buffers (throughput, and whether what comes
//! back is the input).
//!
//! `cargo run --release -p concorde-silicon --example silicon_media` (no Metal work of ours: VideoToolbox only).

use std::sync::mpsc;
use std::time::Instant;

use concorde_mk::clock::{Stats, now_ns};
use concorde_silicon::media::{self, MotionEstimator, PixelBuffer};
use concorde_silicon::stddata;

const W: usize = 1920;
const H: usize = 1080;

/// A frame of `fmt` whose luma is `src` from `off`, row after row (`W` bytes a row), shifted right by `dx` and down
/// by `dy` (what moves in is more source text); chroma, if any, a flat 128.
fn frame(src: &[u8], fmt: u32, off: usize, dx: usize, dy: usize) -> Result<PixelBuffer, String> {
    let pb = media::pixel_buffer(W, H, fmt)?;
    media::with_plane(pb, 0, &mut |y, row| {
        for (x, b) in row[..W].iter_mut().enumerate() {
            let (sx, sy) = ((x + W - dx) % W, (y + H - dy) % H);
            *b = src[(off + sy * W + sx) % src.len()];
        }
    });
    if fmt == media::code(b"420f") {
        media::with_plane(pb, 1, &mut |_, row| row.fill(128));
    }
    Ok(pb)
}

fn main() -> Result<(), String> {
    let d = stddata::load(12)?;
    let src = &d.src;
    println!(
        "source: {:.1} MB of std text as 8-bit luma, {W}x{H} frames ({:.1} MB each)",
        src.len() as f64 / 1e6,
        (W * H) as f64 / 1e6
    );

    println!("\n1. Motion estimation (VTMotionEstimationSession)");
    let t = Instant::now();
    let me = MotionEstimator::new(W as u32, H as u32, 16)?;
    println!(
        "  session made in {:.2} ms; source attributes: {}",
        t.elapsed().as_secs_f64() * 1e3,
        me.source_attributes().replace('\n', " ")
    );
    let fmt = media::code(b"420f");
    let reference = frame(src, fmt, 0, 0, 0)?;
    let moves = [(0usize, 0usize), (8, 4), (33, 0), (64, 0), (128, 0), (256, 0), (512, 0), (0, 16), (0, 64), (0, 128)];
    moves_test(&me, src, fmt, reference, &moves, 16)?;
    let me4 = MotionEstimator::new(W as u32, H as u32, 4)?;
    println!("  4x4 blocks:");
    moves_test(&me4, src, fmt, reference, &[(0, 0), (5, 0), (9, 3), (33, 0), (64, 8)], 4)?;
    drop(me4);
    println!("\n  throughput: 120 estimates submitted back to back, then waited for");
    let frames: Vec<PixelBuffer> = (0..8).map(|k| frame(src, fmt, k * 997, k * 3, 0)).collect::<Result<_, _>>()?;
    let (tx, rx) = mpsc::channel();
    let t = Instant::now();
    for k in 0..120 {
        me.estimate(frames[k % 8], frames[(k + 1) % 8], tx.clone())?;
    }
    me.complete();
    let el = t.elapsed().as_secs_f64();
    let got: Vec<_> = rx.try_iter().collect();
    println!(
        "  {} results in {:.1} ms: {:.0} estimates/s, {:.0} MB/s of luma searched ({} blocks of 16x16 each)",
        got.len(),
        el * 1e3,
        120.0 / el,
        120.0 * (W * H) as f64 / el / 1e6,
        (W / 16) * (H / 16)
    );
    let mut lat = Stats::default();
    for k in 0..30 {
        let (tx, rx) = mpsc::channel();
        let t0 = now_ns();
        me.estimate(frames[k % 8], frames[(k + 1) % 8], tx)?;
        let v = rx.recv().map_err(|e| e.to_string())?;
        lat.push((v.at_ns - t0) as f64 / 1e3);
    }
    println!("  one estimate, submit -> vectors (us): {}", lat.line(0));

    // Beside the CPU: a CPU loop's rate alone and while estimates run.
    let spin = |ms: u64| {
        let t = Instant::now();
        let mut x = 0u64;
        let mut n = 0u64;
        while t.elapsed().as_millis() < ms as u128 {
            for _ in 0..1000 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            }
            n += 1000;
        }
        std::hint::black_box(x);
        n as f64 / ms as f64 / 1e3
    };
    let alone = spin(200);
    let (tx, _rx) = mpsc::channel();
    let h = std::thread::spawn(move || spin(200));
    let t = Instant::now();
    let mut k = 0;
    while t.elapsed().as_millis() < 200 {
        me.estimate(frames[k % 8], frames[(k + 1) % 8], tx.clone())?;
        k += 1;
        if k % 8 == 0 {
            me.complete();
        }
    }
    me.complete();
    let with = h.join().unwrap();
    println!("  a CPU loop: {alone:.0} M steps/s alone, {with:.0} M steps/s while {k} estimates ran");

    // Beside the GPU: streaming-read kernels (4 GiB in 16 command buffers) alone and while estimates run, and the
    // estimates' rate alone and beside the kernels.
    let gpu_reads = |go: std::sync::Arc<std::sync::atomic::AtomicBool>| -> Result<f64, String> {
        let r = concorde_silicon::gpu::rig()?;
        let words = 1usize << 26;
        let big = concorde_silicon::gpu::upload(&r, &vec![1u32; words])?;
        go.store(true, std::sync::atomic::Ordering::Release);
        let mut ns = 0u64;
        for _ in 0..16 {
            ns += concorde_silicon::gpu::mem::read(&r, &big, (words / 4 - 1) as u32, 65536, 256)?.0;
        }
        Ok(ns as f64 / 1e6)
    };
    let go = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let g_alone = gpu_reads(go.clone())?;
    let go = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let g2 = go.clone();
    let h = std::thread::spawn(move || gpu_reads(g2));
    while !go.load(std::sync::atomic::Ordering::Acquire) {
        std::hint::spin_loop();
    }
    let (tx, rx) = mpsc::channel();
    let t = Instant::now();
    let mut k = 0;
    while !h.is_finished() {
        me.estimate(frames[k % 8], frames[(k + 1) % 8], tx.clone())?;
        k += 1;
        if k % 8 == 0 {
            me.complete();
        }
    }
    me.complete();
    let me_rate = k as f64 / t.elapsed().as_secs_f64();
    let g_with = h.join().unwrap()?;
    drop(rx);
    println!(
        "  GPU streaming reads: {g_alone:.2} ms of GPU alone, {g_with:.2} ms while {k} estimates ran ({me_rate:.0} estimates/s beside them)"
    );
    for f in frames {
        media::release(f);
    }
    media::release(reference);

    println!(
        "\n3. The scaler as a copy engine (VTPixelTransferSession; wall and this thread's CPU per call, 40 calls)"
    );
    let xfer = media::Transfer::new()?;
    for (name, w, h, f_in, f_out) in [
        ("1080p 420f -> 420f (copy)", W, H, b"420f", b"420f"),
        ("1080p 420f -> BGRA (convert)", W, H, b"420f", b"BGRA"),
        ("4K 420f -> 420f (copy)", 3840, 2160, b"420f", b"420f"),
        ("4K 420f -> half size 420f (scale)", 3840, 2160, b"420f", b"420f"),
        ("64x64 420f -> 420f (tiny)", 64, 64, b"420f", b"420f"),
    ] {
        let a = media::pixel_buffer(w, h, media::code(f_in))?;
        media::with_plane(a, 0, &mut |y, row| {
            for (x, b) in row.iter_mut().enumerate() {
                *b = src[(y * w + x) % src.len()];
            }
        });
        let (ow, oh) = if name.contains("half") { (w / 2, h / 2) } else { (w, h) };
        let b = media::pixel_buffer(ow, oh, media::code(f_out))?;
        xfer.run(a, b)?;
        let (mut wall, mut cpu) = (Stats::default(), Stats::default());
        for _ in 0..40 {
            let (t0, c0) = (now_ns(), media::thread_cpu_ns());
            xfer.run(a, b)?;
            wall.push((now_ns() - t0) as f64 / 1e3);
            cpu.push((media::thread_cpu_ns() - c0) as f64 / 1e3);
        }
        let mut same = true;
        if f_in == f_out && !name.contains("half") {
            let mut rows_a = vec![];
            media::with_plane(a, 0, &mut |_, r| rows_a.push(r[..w].to_vec()));
            media::with_plane(b, 0, &mut |y, r| same &= r[..w] == rows_a[y][..]);
        }
        let bytes = (w * h * 3 / 2) as f64;
        println!(
            "  {name:<36} wall median {:>7.0} us ({:.1} GB/s of input), CPU {:>6.0} us{}",
            wall.median(),
            bytes / wall.median() / 1e3,
            cpu.median(),
            if f_in == f_out && !name.contains("half") {
                if same { ", luma equal" } else { ", luma DIFFERS" }
            } else {
                ""
            }
        );
        media::release(a);
        media::release(b);
    }
    drop(xfer);

    println!("\n2. Encoders as compressors of compiler data (hardware required, quality 1.0, every frame a key frame)");
    for (name, codec) in
        [("HEVC", media::code(b"hvc1")), ("ProRes 4444", media::code(b"ap4h")), ("H.264", media::code(b"avc1"))]
    {
        let enc = match media::Encoder::new(W as i32, H as i32, codec, 1.0) {
            Ok(e) => e,
            Err(e) => {
                println!("  {name}: {e}");
                continue;
            }
        };
        let frames: Vec<PixelBuffer> = (0..30).map(|k| frame(src, fmt, k * W * H, 0, 0)).collect::<Result<_, _>>()?;
        let t0 = now_ns();
        for (k, f) in frames.iter().enumerate() {
            enc.encode(*f, k as i64)?;
        }
        enc.complete();
        let el = (now_ns() - t0) as f64 / 1e9;
        let (bytes, first_ns, errors) = {
            let o = enc.out.lock().unwrap();
            (o.samples.iter().map(|s| s.0).sum::<usize>(), o.samples.first().map(|s| s.2 - t0).unwrap_or(0), o.errors)
        };
        let decoded = media::decode_all(&enc)?;
        let (mut diff, mut total) = (0usize, 0usize);
        for (k, luma) in decoded.iter().enumerate() {
            for (i, &b) in luma.iter().enumerate() {
                total += 1;
                if b != src[(k * W * H + i) % src.len()] {
                    diff += 1;
                }
            }
        }
        println!(
            "  {name}: 30 frames in {:.1} ms ({:.0} frames/s, {:.0} MB/s of luma), first frame out after {:.1} ms, {:.2} MB out \
             ({:.1}% of the luma), {errors} errors; decoded luma: {diff} of {total} bytes differ ({:.2}%)",
            el * 1e3,
            30.0 / el,
            30.0 * (W * H) as f64 / el / 1e6,
            first_ns as f64 / 1e6,
            bytes as f64 / 1e6,
            100.0 * bytes as f64 / (30.0 * (W * H) as f64),
            100.0 * diff as f64 / total.max(1) as f64
        );
        for f in frames {
            media::release(f);
        }
    }
    Ok(())
}

fn moves_test(
    me: &MotionEstimator,
    src: &[u8],
    fmt: u32,
    reference: PixelBuffer,
    moves: &[(usize, usize)],
    block: usize,
) -> Result<(), String> {
    for &(dx, dy) in moves {
        let cur = frame(src, fmt, 0, dx, dy)?;
        let (tx, rx) = mpsc::channel();
        let t0 = now_ns();
        me.estimate(reference, cur, tx)?;
        me.complete();
        let v = rx.recv().map_err(|e| e.to_string())?;
        let lat = (v.at_ns - t0) as f64 / 1e3;
        if dx == 0 && dy == 0 {
            println!(
                "  vectors: status {}, format {} {}x{} ({} bytes a row); first words {:?}",
                v.status,
                media::fourcc(v.format),
                v.width,
                v.height,
                v.bytes_per_row,
                &v.data[..16.min(v.data.len())]
            );
        }
        // Count the blocks whose vector is the true move (component pairs of i16 in quarter pixels, or of f16 pixels).
        let (mut exact, mut total, mut hist) = (0usize, 0usize, std::collections::BTreeMap::<(i32, i32), usize>::new());
        for y in 0..v.height {
            for x in 0..v.width {
                let o = y * v.bytes_per_row + x * 4;
                let _ = block;
                if o + 4 > v.data.len() {
                    continue;
                }
                let a = i16::from_le_bytes([v.data[o], v.data[o + 1]]);
                let b = i16::from_le_bytes([v.data[o + 2], v.data[o + 3]]);
                let (fa, fb) = (half(a as u16), half(b as u16));
                let key = if media::fourcc(v.format).contains('h') {
                    (fa.round() as i32, fb.round() as i32)
                } else {
                    (a as i32, b as i32)
                };
                *hist.entry(key).or_default() += 1;
                total += 1;
                let want = (-(dx as i32), -(dy as i32));
                if key == want
                    || key == (dx as i32, dy as i32)
                    || key == (want.0 * 4, want.1 * 4)
                    || key == (dx as i32 * 4, dy as i32 * 4)
                {
                    exact += 1;
                }
            }
        }
        let mut top: Vec<_> = hist.into_iter().collect();
        top.sort_by_key(|e| std::cmp::Reverse(e.1));
        println!(
            "  move ({dx:>3},{dy:>2}): {exact:>5} of {total} blocks' vectors are the move ({:.1}%), {lat:.0} us; most common vectors {:?}",
            100.0 * exact as f64 / total.max(1) as f64,
            &top[..4.min(top.len())]
        );
        media::release(cur);
    }
    Ok(())
}

/// An IEEE half as f32.
fn half(h: u16) -> f32 {
    let s = if h >> 15 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f32;
    s * if e == 0 {
        m * 2f32.powi(-24)
    } else if e == 31 {
        f32::INFINITY
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    }
}
