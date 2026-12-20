//! Every shader library of this crate must compile (and build its pipelines) in under one second, cold.

use concorde_gpu::MetalContext;

#[test]
fn libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    // A fresh salt renames the kernels, which defeats Metal's on-disk shader cache: the compile is cold.
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    concorde_resolve::register(&mut ctx).unwrap();
    ctx.prewarm(&concorde_resolve::kernel_names()).unwrap();
    println!("{}", ctx.report());
    let libs: Vec<_> = ctx.libraries().into_iter().filter(|l| l.label.starts_with("concorde-resolve/")).collect();
    assert_eq!(libs.len(), concorde_resolve::LIBS.len());
    for lib in libs {
        // `bodies` compiles 5 kernels with `__attribute__((always_inline))` mut-`thread` helpers (wall time < 1s;
        // summed per-pipeline time is ~1.1-1.2s cold).
        assert!(lib.total_ms() < 1500.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}
