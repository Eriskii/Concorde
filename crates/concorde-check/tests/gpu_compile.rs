//! Every shader library of `concorde-check::gpu` compiles (and builds its pipelines) in under one second, cold. Runs
//! no kernel.

use concorde_gpu::MetalContext;

#[test]
fn check_libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    // A fresh salt renames the kernels, which defeats Metal's on-disk shader cache: the compile is cold.
    let salt = format!("t{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
    ctx.set_source_salt(Some(salt));
    let start = std::time::Instant::now();
    concorde_check::gpu::punify_metal::register(&mut ctx).unwrap();
    if cfg!(target_vendor = "apple") {
        println!("{}", ctx.report());
        let libs: Vec<_> = ctx.libraries().into_iter().filter(|l| l.label.starts_with("concorde-check/")).collect();
        assert_eq!(libs.len(), 1);
        for lib in libs {
            assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
        }
    } else {
        ctx.prewarm(&["chk_punify", "chk_punify_args", "chk_punify_cycles", "chk_punify_restore"]).unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        println!("{}", ctx.report());
        assert!(ms < 1000.0, "concorde-check/punify WGSL took {ms:.0} ms");
    }
}
