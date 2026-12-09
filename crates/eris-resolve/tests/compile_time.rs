//! Every shader library of this crate must compile (and build its pipelines) in under one second, cold.

use eris_gpu::MetalContext;

#[test]
fn libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    // A fresh salt renames the kernels, which defeats Metal's on-disk shader cache: the compile is cold.
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    eris_resolve::register(&mut ctx).unwrap();
    ctx.prewarm(&eris_resolve::kernel_names()).unwrap();
    println!("{}", ctx.report());
    let libs: Vec<_> = ctx.libraries().into_iter().filter(|l| l.label.starts_with("eris-resolve/")).collect();
    assert_eq!(libs.len(), eris_resolve::LIBS.len());
    for lib in libs {
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}
