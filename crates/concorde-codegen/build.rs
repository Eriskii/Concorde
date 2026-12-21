//! Generates the stencil table (`stencils.bin`), its metadata and the Metal `#define` header at build time.

#[path = "src/opcodes.rs"]
#[allow(dead_code)]
mod opcodes;
#[path = "src/stencil_gen/mod.rs"]
#[allow(dead_code)]
mod stencil_gen;

use std::fmt::Write as _;

fn main() {
    println!("cargo:rerun-if-changed=src/opcodes.rs");
    println!("cargo:rerun-if-changed=src/stencil_gen");
    println!("cargo:rerun-if-changed=build.rs");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let table = stencil_gen::generate();
    let (blob, meta) = stencil_gen::serialize(&table);
    let bytes: Vec<u8> = blob.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(out.join("stencils.bin"), bytes).unwrap();
    let mut m = String::new();
    let _ = writeln!(m, "pub const N_STENCILS: usize = {};", meta.n_stencils);
    let _ = writeln!(m, "pub const STENCIL_WORDS: usize = {};", meta.n_words);
    let _ = writeln!(m, "pub const STENCIL_HOLES: usize = {};", meta.n_holes);
    let _ = writeln!(m, "pub const STENCIL_BLOB_WORDS: usize = {};", meta.total_words);
    let _ = writeln!(m, "pub const MAX_WORDS: [u8; 128] = {:?};", table.max_words);
    std::fs::write(out.join("stencil_meta.rs"), m).unwrap();
    std::fs::write(out.join("cg_consts.metal"), stencil_gen::metal_defines()).unwrap();
    std::fs::write(out.join("cg_consts.wgsl"), stencil_gen::wgsl_consts()).unwrap();
}
