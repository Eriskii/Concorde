//! Every shader library of this crate must compile (and build its pipelines) in under one second, cold.

use concorde_gpu::MetalContext;

#[test]
fn libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    // A fresh salt renames the kernels, which defeats Metal's on-disk shader cache: the compile is cold.
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    concorde_syntax::register(&mut ctx).unwrap();
    println!("{}", ctx.report());
    for lib in ctx.libraries().iter().filter(|l| l.label.starts_with("concorde-syntax/")) {
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}
