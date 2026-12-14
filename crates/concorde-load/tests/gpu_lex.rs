//! Co-processed GPU + CPU lexing in `concorde-load` must produce bit-for-bit identical `Loaded` outputs to pure CPU
//! lexing (`CONCORDE_LOAD_LEX=cpu`).

use concorde_load::{LoadOptions, Loader, UserCrate, gpu_lex_files_count, library_dir, warm_gpu_lexer};

fn write(dir: &std::path::Path, rel: &str, text: &str) {
    let p = dir.join(rel);
    if let Some(parent) = p.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(p, text).unwrap();
}

#[test]
fn gpu_co_lex_matches_cpu_exact() {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return;
    }
    let tmp = std::env::temp_dir().join(format!("concorde-load-gpu-lex-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut big_a = String::new();
    let mut big_b = String::new();
    for i in 0..1600 {
        big_a.push_str(&format!("pub fn alpha_{i}(x: u32) -> u32 {{ let y = {i}u32; x.wrapping_add(y) }}\n"));
        big_b.push_str(&format!("pub struct Beta{i} {{ pub r#type: u32, pub v: &'static str }}\n"));
    }
    assert!(big_a.len() >= 64 << 10 && big_b.len() >= 64 << 10);
    write(&tmp, "src/lib.rs", "pub mod big_a;\npub mod big_b;\npub mod small;\n");
    write(&tmp, "src/big_a.rs", &big_a);
    write(&tmp, "src/big_b.rs", &big_b);
    write(&tmp, "src/small.rs", "pub fn tiny() -> u32 { 42u32 }\n");

    let mut opts = LoadOptions::new(library_dir());
    opts.std = false;
    opts.user = Some(UserCrate {
        name: "gpu_lex_test".into(),
        root: tmp.join("src/lib.rs"),
        edition: 2021,
        ..Default::default()
    });

    // Ensure Metal device is booted and the background GPU co-lexer is warmed up before comparing.
    let _ctx = concorde_gpu::MetalContext::empty().unwrap();
    assert!(warm_gpu_lexer(), "GPU co-lexer should warm up when Metal is ready");

    // Run 1: GPU + CPU co-lexing enabled.
    unsafe { std::env::remove_var("CONCORDE_LOAD_LEX") };
    let before = gpu_lex_files_count();
    let gpu = Loader::shared().load(opts.clone()).unwrap();
    let after = gpu_lex_files_count();
    assert!(after > before, "expected at least one >=64 KiB file to lex on GPU (before={before}, after={after})");

    // Run 2: pure CPU lexing (`CONCORDE_LOAD_LEX=cpu`).
    unsafe { std::env::set_var("CONCORDE_LOAD_LEX", "cpu") };
    let cpu = Loader::shared().load(opts).unwrap();
    unsafe { std::env::remove_var("CONCORDE_LOAD_LEX") };

    assert_eq!(gpu.n_tokens, cpu.n_tokens, "n_tokens");
    assert_eq!(gpu.n_nodes, cpu.n_nodes, "n_nodes");
    assert_eq!(gpu.file_tok, cpu.file_tok, "file_tok");
    assert_eq!(gpu.file_node, cpu.file_node, "file_node");
    assert_eq!(gpu.kind(), cpu.kind(), "kind");
    assert_eq!(gpu.flags(), cpu.flags(), "flags");
    assert_eq!(gpu.lo(), cpu.lo(), "lo");
    assert_eq!(gpu.hi(), cpu.hi(), "hi");
    assert_eq!(gpu.aux(), cpu.aux(), "aux");
    assert_eq!(gpu.head(), cpu.head(), "head");
    assert_eq!(gpu.parent(), cpu.parent(), "parent");
    assert_eq!(gpu.size(), cpu.size(), "size");
    assert_eq!(gpu.tok_lo(), cpu.tok_lo(), "tok_lo");
    assert_eq!(gpu.tok_hi(), cpu.tok_hi(), "tok_hi");
    assert_eq!(gpu.payload(), cpu.payload(), "payload");
    assert_eq!(gpu.sym_lo(), cpu.sym_lo(), "sym_lo");
    assert_eq!(gpu.sym_hi(), cpu.sym_hi(), "sym_hi");

    let _ = std::fs::remove_dir_all(&tmp);
}
