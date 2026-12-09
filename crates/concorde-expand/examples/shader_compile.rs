//! Builds one concorde-expand library cold (salted) and prints its compile time. `cargo run --release -p concorde-expand
//! --example shader_compile -- match|plan|write`.
use concorde_gpu::MetalContext;
fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "write".into());
    let mut ctx = MetalContext::empty().unwrap();
    ctx.set_source_salt(Some(format!("c{}", std::process::id())));
    concorde_expand::gpu::register(&mut ctx).unwrap();
    let k = match which.as_str() {
        "match" => "exp_match",
        "plan" => "exp_plan",
        _ => "exp_write",
    };
    let t = std::time::Instant::now();
    ctx.prewarm(&[k]).unwrap();
    println!("{which}: {:.0} ms\n{}", t.elapsed().as_secs_f64() * 1e3, ctx.report());
}
