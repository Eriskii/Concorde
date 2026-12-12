//! Every shader library of the GPU checker compiles (and builds its pipelines) in under one second, cold. Runs no
//! kernel.

use concorde_gpu::MetalContext;

#[test]
fn check_libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    // A fresh salt renames the kernels, which defeats Metal's on-disk shader cache: the compile is cold.
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    let header = concorde_check::gpu::msl::header();
    ctx.add_libraries(&concorde_check::gpu::metal::specs(&header)).unwrap();
    ctx.add_libraries(&concorde_check::gpu::resident_metal::specs()).unwrap();
    ctx.add_libraries(&concorde_check::gpu::punify_metal::specs()).unwrap();
    println!("{}", ctx.report());
    let libs: Vec<_> = ctx.libraries().into_iter().filter(|l| l.label.starts_with("concorde-check/")).collect();
    assert_eq!(libs.len(), 7);
    for lib in libs {
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}
