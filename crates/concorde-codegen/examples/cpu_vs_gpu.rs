//! CPU twin vs GPU back end, warm and in one process: `cpu_vs_gpu <outdir> [reps]`. Prints the median wall time of
//! the whole `compile` call (image build to finished file) per program, plus the CPU stage split.
//! Run with `cargo run --release -p concorde-codegen --example cpu_vs_gpu`.

use concorde_codegen::compile::Backend;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::ir::ModuleBuf;
use concorde_codegen::{demos, opcheck};
use concorde_gpu::MetalContext;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "/tmp".into());
    let reps: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(15);
    let mut ctx = MetalContext::empty().unwrap();
    let (be, _) = Backend::new(&mut ctx, None).unwrap();
    let cpu = CpuBackend::new();
    type Mk = Box<dyn Fn(&MetalContext) -> Result<ModuleBuf, String>>;
    let progs: Vec<(&str, Mk)> = vec![
        ("hello", Box::new(demos::hello)),
        ("fib_sum", Box::new(demos::fib_sum)),
        ("tree300", Box::new(|g| demos::tree(g, 300))),
        ("tree5k", Box::new(|g| demos::tree(g, 5_000))),
        ("tree50k", Box::new(|g| demos::tree(g, 50_000))),
        ("opcheck", Box::new(|g| opcheck::build(g).map(|r| r.0))),
    ];
    println!(
        "{:<9} {:>8} {:>10} | {:>9} {:>9} | cpu split ms: image meas+scan layout emit sha write",
        "prog", "ops", "bytes", "gpu ms", "cpu ms"
    );
    for (name, mk) in progs {
        let m = mk(&ctx).unwrap();
        let (mut g, mut c) = (Vec::new(), Vec::new());
        let mut last = None;
        let mut bytes = 0;
        for _ in 0..reps {
            let tm = be.compile(&ctx, &m, &format!("{dir}/g_{name}"), true).unwrap();
            g.push(tm.total_ms);
            bytes = tm.file_bytes;
            let tc = cpu.compile(&m, &format!("{dir}/c_{name}")).unwrap();
            c.push(tc.total_ms);
            last = Some(tc);
        }
        let t = last.unwrap();
        println!(
            "{name:<9} {:>8} {bytes:>10} | {:>9.3} {:>9.3} | {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}",
            m.n_ops,
            median(g),
            median(c),
            t.image_ms,
            t.measure_scan_ms,
            t.layout_image_ms,
            t.emit_ms,
            t.sha_ms,
            t.write_ms
        );
    }
}
