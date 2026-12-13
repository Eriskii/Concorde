//! Does the one-thread keep-awake lease (`base::Awake`) also keep the GPU's clocks up, as the boot's clock pump does
//! (86 command buffers of full-width FMA work in the front)? After the GPU idled, the same burst of real work runs
//! after 30 ms of nothing, of the keep-awake lease, or of the pump; its GPU time tells the clocks.
//!
//!     CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-mk --example mk_clock -- [runs=9] [lead_ms=30]

use std::time::Duration;

use concorde_gpu::boot;
use concorde_mk::base::Awake;
use concorde_mk::clock::{Stats, now_ns, spin_until};
use concorde_mk::rig::{Rig, refuse_if_tripped};

const SRC: &str = "#include <metal_stdlib>
using namespace metal;
kernel void mk_burn(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
    float x = float(gid) * 1e-7f + 1.0f;
    float y = 0.5f;
    for (uint i = 0; i < min(iters, 400u); i++) {
        x = fma(x, 1.0000001f, y);
        y = fma(y, 0.9999999f, x * 1e-9f);
    }
    out[gid] = x + y;
}
";

const GRID: usize = 1 << 20;

fn num<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    args.iter().find_map(|a| a.strip_prefix(key)?.strip_prefix('=')?.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (runs, lead_ms): (usize, u64) = (num(&args, "runs", 9), num(&args, "lead_ms", 30));
    refuse_if_tripped();
    let mut rig = Rig::new().unwrap();
    rig.library("mk_burn", SRC, &["mk_burn"]).unwrap();
    let out = rig.ctx.alloc_buffer::<f32>(GRID).unwrap();
    let burst = |rig: &Rig| {
        let b = rig.ctx.begin_batch().unwrap();
        b.bind_pipeline(rig.pso("mk_burn"));
        b.set_buffer(0, &out);
        b.set_bytes(1, &360u32);
        for _ in 0..4 {
            b.dispatch_threads(GRID, 256);
        }
        b.commit().wait().unwrap()
    };
    burst(&rig);
    let mut st: [Stats; 3] = Default::default();
    for _ in 0..runs {
        for (i, st) in st.iter_mut().enumerate() {
            std::thread::sleep(Duration::from_millis(300)); // the GPU idles and its clocks drop
            let until = now_ns() + lead_ms * 1_000_000;
            // The keep-awake lease runs on until after the burst; `CommandBatch::commit` stops the pump.
            let awake = (i == 1).then(|| Awake::start(&mut rig).unwrap());
            if i == 2 {
                boot::pump_start();
            }
            spin_until(until);
            st.push(burst(&rig));
            drop(awake);
        }
    }
    println!("4 dispatches of 1M threads x 360 FMA pairs after 300 ms idle, then {lead_ms} ms of:");
    for (name, s) in ["nothing", "the one-thread keep-awake lease", "the clock pump"].iter().zip(&st) {
        println!("  {name:<32} GPU ms {}", s.line(2));
    }
    refuse_if_tripped();
}
