#![cfg(target_vendor = "apple")]
mod common;

use concorde_gpu::MetalContext;

fn salted_ctx() -> MetalContext {
    let mut ctx = MetalContext::empty().unwrap();
    // The salt renames the kernels, so Metal's on-disk shader cache cannot hit: these are cold numbers.
    let salt = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    ctx.set_source_salt(Some(format!("s{salt}")));
    ctx
}

/// Every library must build, from source, in under 1 s: library compile plus all its pipeline creations, built
/// one library at a time so that no other compile competes for the compiler service.
#[test]
fn every_library_builds_cold_in_under_one_second() {
    let mut ctx = salted_ctx();
    let specs = concorde_gpu::all_specs();
    assert!(specs.len() >= 5);
    for spec in &specs {
        ctx.add_libraries(&[*spec]).unwrap();
    }
    println!("{}", ctx.report());
    let libs = ctx.libraries();
    assert_eq!(libs.len(), specs.len());
    for lib in &libs {
        assert!(lib.total_ms() < 1000.0, "library {} took {:.1} ms", lib.label, lib.total_ms());
    }
}

/// Building everything at once (parallel) must also stay well under a second in total.
#[test]
fn all_libraries_prewarm_in_parallel_cold() {
    let mut ctx = salted_ctx();
    concorde_gpu::register_all(&mut ctx).unwrap();
    assert!(ctx.libraries().is_empty(), "register_all must be lazy");
    ctx.prewarm_all().unwrap();
    println!("{}", ctx.report());
    assert!(ctx.registration_ms() < 1000.0, "prewarm_all took {:.1} ms", ctx.registration_ms());
    assert_eq!(ctx.libraries().len(), concorde_gpu::all_specs().len());
}

#[test]
fn only_needed_kernels_are_built() {
    let ctx = common::ctx();
    ctx.prewarm(&["ops_fill_u32"]).unwrap();
    let libs = ctx.libraries();
    assert_eq!(libs.len(), 1);
    assert_eq!(libs[0].pipelines.len(), 1);
    assert!(ctx.prewarm(&["no_such_kernel"]).is_err());
}

/// Every kernel is dispatched with 256 threads per group, so every pipeline must allow at least that many.
#[test]
fn every_pipeline_supports_256_threads_per_group() {
    use objc2_metal::MTLComputePipelineState;
    let ctx = common::ctx();
    ctx.prewarm_all().unwrap();
    for lib in ctx.libraries() {
        for p in &lib.pipelines {
            let max = ctx.pipeline(&p.name).maxTotalThreadsPerThreadgroup();
            assert!(max >= 256, "{} allows only {max} threads per group", p.name);
        }
    }
}

#[test]
fn registering_twice_is_a_no_op() {
    let mut ctx = common::ctx();
    ctx.prewarm_all().unwrap();
    let before = ctx.libraries().len();
    concorde_gpu::register_all(&mut ctx).unwrap();
    ctx.prewarm_all().unwrap();
    assert_eq!(ctx.libraries().len(), before);
}

#[test]
fn duplicate_kernel_names_in_a_new_library_are_rejected() {
    let mut ctx = common::ctx();
    let src = "#include <metal_stdlib>\nkernel void ops_fill_u32() {}\n";
    let err = ctx.add_library("test/dup", &[("dup.metal", src)], &["ops_fill_u32"]).unwrap_err();
    assert!(err.contains("already registered"), "{err}");
}

#[test]
fn compile_errors_are_reported_with_the_library_name() {
    let mut ctx = common::ctx();
    let err = ctx.add_library("test/broken", &[("broken.metal", "this is not metal")], &["k"]).unwrap_err();
    assert!(err.contains("test/broken"), "{err}");
}
