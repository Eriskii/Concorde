//! Every Metal library of this crate builds in under a second, cold (kernel names salted so Metal's on-disk cache
//! cannot hide the compile).
use concorde_gpu::MetalContext;

#[test]
fn libraries_compile_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    ctx.set_source_salt(Some(format!("ct{}", std::process::id())));
    concorde_expand::gpu::register(&mut ctx).unwrap();
    ctx.prewarm(&["exp_match", "exp_plan", "exp_write"]).unwrap();
    for lib in ctx.libraries() {
        println!("{lib}");
        assert!(lib.total_ms() < 1000.0, "{} took {:.0} ms", lib.label, lib.total_ms());
    }
}
