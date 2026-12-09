//! Compile-time probe: reads the shaders from disk (no Rust rebuild needed), compiles each kernel on its own with a
//! fresh salt (cold, one at a time) and prints library compile and pipeline creation times.
//!
//! `cargo run --release -p concorde-lex --example compile_probe`

use std::time::Instant;

use concorde_gpu::{LibrarySpec, MetalContext};

fn main() -> Result<(), String> {
    let dir = format!("{}/shaders", env!("CARGO_MANIFEST_DIR"));
    let read = |n: &str| std::fs::read_to_string(format!("{dir}/{n}")).unwrap();
    let files: Vec<(String, String)> = [
        "token_defs.h",
        "lex_util.metal",
        "lex_scan.metal",
        "lex_token.metal",
        "lex_range.metal",
        "lex_kernels.metal",
        "lex_misc.metal",
    ]
    .iter()
    .map(|n| (n.to_string(), read(n)))
    .collect();
    let sources: Vec<(&str, &str)> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let only: Option<String> = std::env::args().nth(1);
    for kernel in concorde_lex::LEX_KERNELS {
        if only.as_ref().is_some_and(|o| o != kernel) {
            continue;
        }
        let mut ctx = MetalContext::empty()?;
        let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        ctx.set_source_salt(Some(format!("p{n}")));
        ctx.declare_libraries(&[LibrarySpec {
            label: "probe",
            sources: &sources,
            kernels: concorde_lex::LEX_KERNELS,
        }])?;
        let t = Instant::now();
        ctx.prewarm(&[kernel])?;
        println!(
            "{kernel:<14} {:>8.1} ms  | {}",
            t.elapsed().as_secs_f64() * 1000.0,
            ctx.libraries().iter().map(|l| format!("compile {:.1} ms", l.compile_ms)).collect::<Vec<_>>().join(", ")
        );
    }
    Ok(())
}
