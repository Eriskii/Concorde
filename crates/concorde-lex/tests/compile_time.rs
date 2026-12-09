//! Every lexer library must compile (library + all pipelines) in under a second, cold.

use concorde_gpu::MetalContext;
use concorde_lex::{Lexer, TOKEN_DEFS_METAL};

#[test]
fn libraries_compile_cold_in_under_a_second() {
    let mut ctx = MetalContext::empty().unwrap();
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    ctx.set_source_salt(Some(format!("t{n}")));
    Lexer::new(&mut ctx).unwrap();
    let libs = ctx.libraries();
    assert_eq!(libs.len(), 2);
    for l in &libs {
        println!("{l}");
        assert!(l.total_ms() < 1000.0, "{} took {:.0} ms", l.label, l.total_ms());
    }
}

#[test]
fn token_defs_header_compiles_in_another_library() {
    let mut ctx = MetalContext::empty().unwrap();
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void probe_defs(device uint* o [[buffer(0)]]) {\n    o[0] = TK_ERROR + TF_DOC_BLOCK + LEX_ERR_BAD_IDENT + SYM_UNDERSCORE + SYM_FIRST_DYNAMIC;\n}\n";
    ctx.add_library("probe", &[("token_defs.h", TOKEN_DEFS_METAL), ("probe.metal", src)], &["probe_defs"]).unwrap();
    let out = ctx.alloc_zeroed::<u32>(1).unwrap();
    let b = ctx.begin_batch().unwrap();
    b.bind_pipeline(ctx.pipeline("probe_defs"));
    b.set_buffer(0, &out);
    b.dispatch_threads(1, 1);
    b.commit_and_wait().unwrap();
    assert_eq!(out.as_slice()[0], 20 + 8 + 13 + 52 + concorde_lex::sym::FIRST_DYNAMIC);
}
