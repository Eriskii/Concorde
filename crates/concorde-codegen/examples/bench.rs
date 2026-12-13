//! One fresh-process measurement of the GPU back end: `bench <prog> <outdir> [--salt S] [--no-touch] [--stages]
//! [--report]` with prog in hello|fib|tree300|tree50k|opcheck. Prints stage timings; run it repeatedly from outside for
//! cold-process wall times. `--salt` (a unique alphanumeric word) defeats the system shader cache, `--no-touch` skips
//! the dirty-page touch, `--stages` times every stage in its own command buffer, `--report` prints concorde-gpu's
//! per-library report.

use std::time::Instant;

use concorde_codegen::compile::Backend;
use concorde_codegen::demos;
use concorde_codegen::opcheck;
use concorde_gpu::MetalContext;

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let salt = args.iter().position(|a| a == "--salt").and_then(|i| args.get(i + 1)).cloned();
    let mut plain = args.iter().filter(|a| !a.starts_with("--") && Some(*a) != salt.as_ref());
    let prog = plain.next().cloned().unwrap_or_else(|| "hello".into());
    let dir = plain.next().cloned().unwrap_or_else(|| "/tmp".into());
    let touch = !flag("--no-touch");
    let mut ctx = MetalContext::empty().unwrap();
    let dev_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (mut be, setup) = Backend::new(&mut ctx, salt.as_deref()).unwrap();
    be.split_stages = flag("--stages");
    let t = Instant::now();
    let m = match prog.as_str() {
        "hello" => demos::hello(&ctx),
        "fib" => demos::fib_sum(&ctx),
        "tree300" => demos::tree(&ctx, 300),
        "tree50k" => demos::tree(&ctx, 50_000),
        "opcheck" => opcheck::build(&ctx).map(|r| r.0),
        _ => panic!("unknown program"),
    }
    .unwrap();
    let ir_ms = t.elapsed().as_secs_f64() * 1e3;
    let path = format!("{dir}/{prog}");
    let tm = be.compile(&ctx, &m, &path, touch).unwrap();
    let total = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "prog={prog} ops={} bytes={} text_bytes={} | device_queue={dev_ms:.2} shaders_pipelines={:.2} stencils={:.3} | \
         frontend_IR={ir_ms:.2} | backend: image={:.3} file={:.3} buffers={:.3} encode={:.3} gpu_wall={:.3} \
         gpu_busy={:.3} touch={:.3} finish={:.3} backend_total={:.3} | in_process_total={total:.2}",
        m.n_ops,
        tm.file_bytes,
        tm.text_bytes,
        setup.shaders_ms,
        setup.stencil_upload_ms,
        tm.image_ms,
        tm.file_ms,
        tm.buffers_ms,
        tm.encode_ms,
        tm.gpu_wall_ms,
        tm.gpu_busy_ms,
        tm.touch_ms,
        tm.finish_ms,
        tm.total_ms,
    );
    if flag("--report") {
        println!("{}", ctx.report());
    }
    if !tm.stage_ms.is_empty() {
        let s: Vec<String> = tm.stage_ms.iter().map(|(n, ms)| format!("{n}={ms:.3}")).collect();
        println!("stages (gpu ms): {}", s.join(" "));
    }
}
