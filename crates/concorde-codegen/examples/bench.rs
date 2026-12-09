//! One fresh-process measurement: `bench <prog> <outdir>` with prog in hello|fib|tree300|tree50k|opcheck.
//! Prints stage timings; run it repeatedly from outside for cold-process wall times.
//! Env: CONCORDE_SALT=<unique alnum> defeats the system shader cache, CONCORDE_TOUCH=0 skips the dirty-page touch,
//! CONCORDE_STAGES=1 times every stage in its own command buffer, CONCORDE_REPORT=1 prints concorde-gpu's per-library report.

use std::time::Instant;

use concorde_codegen::compile::Backend;
use concorde_codegen::demos;
use concorde_codegen::opcheck;
use concorde_gpu::MetalContext;

fn main() {
    let t0 = Instant::now();
    let prog = std::env::args().nth(1).unwrap_or_else(|| "hello".into());
    let dir = std::env::args().nth(2).unwrap_or_else(|| "/tmp".into());
    let salt = std::env::var("CONCORDE_SALT").ok();
    let touch = std::env::var("CONCORDE_TOUCH").map(|v| v != "0").unwrap_or(true);
    let mut ctx = MetalContext::empty().unwrap();
    let dev_ms = t0.elapsed().as_secs_f64() * 1e3;
    let (mut be, setup) = Backend::new(&mut ctx, salt.as_deref()).unwrap();
    be.split_stages = std::env::var_os("CONCORDE_STAGES").is_some();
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
    if std::env::var_os("CONCORDE_REPORT").is_some() {
        println!("{}", ctx.report());
    }
    if !tm.stage_ms.is_empty() {
        let s: Vec<String> = tm.stage_ms.iter().map(|(n, ms)| format!("{n}={ms:.3}")).collect();
        println!("stages (gpu ms): {}", s.join(" "));
    }
}
