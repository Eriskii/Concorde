//! Every unit at once: the CPU cores (NEON classification on 12 threads), one SME stream (fp32 outer products), the
//! GPU's tensor ops (int8 products) and the Neural Engine (a chain of 1x1 convolutions), first each alone, then all
//! together, to see whether one slows another (shared power, clocks, memory). Rates are work per second over each
//! phase; the CPU's clock is sampled on one of its threads. The GPU is driven from the main thread (its context stays
//! on one thread), in bounded command buffers. Run with nothing else of ours on the GPU.
//!
//! `cargo run --release -p concorde-hw --example hw_all [-- SECONDS]`

use concorde_hw::ane::{Ane, Program, blob_f16, f16_of, mil_head, mil_tail};
use concorde_hw::gpumx::{Mx, Repeat};
use concorde_hw::util::{Qos, clock_ghz, median, on_super_core};
use concorde_hw::{neon, sme};
use objc2::msg_send;
use objc2::runtime::{AnyClass, AnyObject};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

const C: usize = 1024;
const S: usize = 1024;
const L: usize = 8;
const GPU_N: usize = 1024;

#[derive(Default, Clone, Debug)]
struct Rates {
    cpu_gbs: f64,
    cpu_ghz: f64,
    sme_gmacs: f64,
    sme_super: f64,
    gpu_tops: f64,
    gpu_wall_tops: f64,
    ane_tflops: f64,
}

fn thermal() -> isize {
    let cls = AnyClass::get(c"NSProcessInfo").unwrap();
    let pi: *mut AnyObject = unsafe { msg_send![cls, processInfo] };
    unsafe { msg_send![pi, thermalState] }
}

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

fn main() {
    let secs: f64 = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(3.0);
    let dur = Duration::from_secs_f64(secs);
    let mx = Mx::new(None).expect("GPU");
    let rep = mx.repeat_buffers(GPU_N).expect("buffers");
    let src: Arc<Vec<u8>> = Arc::new((0..1usize << 20).map(|i| (i * 7 + i / 13) as u8).collect());
    println!("thermal state before: {} (0 nominal .. 3 critical); {secs} s per phase", thermal());
    let phases: [(&str, [bool; 4]); 5] = [
        ("CPU alone", [true, false, false, false]),
        ("SME alone", [false, true, false, false]),
        ("GPU alone", [false, false, true, false]),
        ("ANE alone", [false, false, false, true]),
        ("all at once", [true, true, true, true]),
    ];
    let mut alone = Rates::default();
    for (name, on) in phases {
        let r = phase(dur, on, &mx, &rep, &src);
        let single = on.iter().filter(|&&x| x).count() == 1;
        if single && on[0] {
            alone.cpu_gbs = r.cpu_gbs;
        }
        if single && on[1] {
            alone.sme_gmacs = r.sme_gmacs;
        }
        if single && on[2] {
            alone.gpu_tops = r.gpu_tops;
        }
        if single && on[3] {
            alone.ane_tflops = r.ane_tflops;
        }
        println!(
            "{name:<12} CPU 12 thr {:6.1} GB/s at {:.2} GHz | SME {:6.0} G mul-add/s ({:.0}% Super) | GPU int8 {:5.1} TOP/s ({:5.1} by wall) | ANE fp16 {:5.2} TFLOP/s",
            r.cpu_gbs,
            r.cpu_ghz,
            r.sme_gmacs,
            100.0 * r.sme_super,
            r.gpu_tops,
            r.gpu_wall_tops,
            r.ane_tflops
        );
        if !single {
            let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
            println!(
                "all at once against alone: CPU {:.0}%, SME {:.0}%, GPU {:.0}%, ANE {:.0}%",
                pct(r.cpu_gbs, alone.cpu_gbs),
                pct(r.sme_gmacs, alone.sme_gmacs),
                pct(r.gpu_tops, alone.gpu_tops),
                pct(r.ane_tflops, alone.ane_tflops)
            );
        }
    }
    println!("thermal state after: {}", thermal());
}

fn phase(dur: Duration, on: [bool; 4], mx: &Mx, rep: &Repeat, src: &Arc<Vec<u8>>) -> Rates {
    let stop = Arc::new(AtomicBool::new(false));
    let mut hs: Vec<std::thread::JoinHandle<(usize, f64, f64)>> = vec![];
    let parties = 1 + if on[0] { 12 } else { 0 } + on[1] as usize + on[3] as usize;
    let bar = Arc::new(Barrier::new(parties));
    if on[0] {
        for t in 0..12 {
            let (stop, src, bar) = (stop.clone(), src.clone(), bar.clone());
            hs.push(std::thread::spawn(move || {
                Qos::Initiated.set();
                let tbl = neon::class_table();
                let mut out = vec![0u8; src.len()];
                bar.wait();
                let (mut bytes, mut ghz) = (0usize, vec![]);
                while !stop.load(Ordering::Relaxed) {
                    neon::classify_neon(&src, &mut out, &tbl);
                    bytes += src.len();
                    if t == 0 && ghz.len() < 64 && bytes % (64 << 20) == 0 {
                        ghz.push(clock_ghz());
                    }
                }
                (0, bytes as f64, median(&ghz))
            }));
        }
    }
    if on[1] {
        let (stop, bar) = (stop.clone(), bar.clone());
        hs.push(std::thread::spawn(move || {
            Qos::Interactive.set();
            bar.wait();
            let (mut chunks, mut sup) = (0usize, 0usize);
            while !stop.load(Ordering::Relaxed) {
                sup += on_super_core() as usize;
                sme::mopa(sme::Mopa::F32, 20_000, false);
                chunks += 1;
            }
            (1, (chunks * 20_000 * 8 * 256) as f64, sup as f64 / chunks.max(1) as f64)
        }));
    }
    if on[3] {
        let (stop, bar) = (stop.clone(), bar.clone());
        hs.push(std::thread::spawn(move || {
            let ane = Ane::open().expect("engine");
            let w: Vec<u16> = vec![f16_of(1.0 / C as f32); C * C];
            let p = Program::compile(
                &ane,
                &conv_mil(C, S, L),
                &[("weights/weight.bin", blob_f16(&w))],
                &[C * S * 2],
                &[C * S * 2],
            )
            .expect("engine program");
            p.inputs[0].write(&vec![0u8; C * S * 2]);
            bar.wait();
            let mut n = 0usize;
            while !stop.load(Ordering::Relaxed) {
                p.eval().expect("engine");
                n += 1;
            }
            (3, n as f64 * L as f64 * 2.0 * (C * C * S) as f64, 0.0)
        }));
    }
    bar.wait();
    let t0 = Instant::now();
    let (mut gpu_n, mut gpu_ms) = (0usize, 0.0);
    if on[2] {
        while t0.elapsed() < dur {
            gpu_ms += mx.repeat_i8(rep, 10).expect("gpu");
            gpu_n += 10;
        }
    } else {
        std::thread::sleep(dur);
    }
    stop.store(true, Ordering::Relaxed);
    let mut rs: Vec<(usize, f64, f64)> = hs.into_iter().map(|h| h.join().unwrap()).collect();
    let el = t0.elapsed().as_secs_f64();
    if on[2] {
        rs.push((2, gpu_n as f64 * 2.0 * (GPU_N as f64).powi(3), gpu_ms));
    }
    let mut r = Rates::default();
    let ghz: Vec<f64> = rs.iter().filter(|x| x.0 == 0 && x.2 > 0.0).map(|x| x.2).collect();
    r.cpu_gbs = rs.iter().filter(|x| x.0 == 0).map(|x| x.1).sum::<f64>() / el / 1e9;
    r.cpu_ghz = median(&ghz);
    for &(k, work, extra) in &rs {
        match k {
            1 => {
                r.sme_gmacs = work / el / 1e9;
                r.sme_super = extra;
            }
            2 => {
                r.gpu_tops = work / (extra / 1e3) / 1e12;
                r.gpu_wall_tops = work / el / 1e12;
            }
            3 => r.ane_tflops = work / el / 1e12,
            _ => {}
        }
    }
    r
}
