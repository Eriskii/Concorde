//! Writes the std graph's tokens, as the CPU loader lexes them, in the token cache format of concorde-syntax's
//! `cpu_bench` (`make-cache` lexes with the GPU lexer, which is gated): `cpu_bench profile|run|fresh FILE` then measures
//! the CPU parser on the whole graph without a Metal device.
//!
//! `cargo run --release -p concorde-front --example parse_cache -- FILE [--lazy]`

/// The driver's allocator, as in a build.
#[global_allocator]
static ALLOC: concorde_cpu::mem::Counting = concorde_cpu::mem::Counting;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: parse_cache FILE [--lazy]");
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let lib =
        std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library");
    let loader = concorde_load::Loader::new(0).expect("loader");
    let mut opts = concorde_load::LoadOptions::new(&lib);
    opts.lazy = args.iter().any(|a| a == "--lazy");
    let ld = loader.load(opts).expect("load");
    let n = ld.n_tokens;
    let nf = ld.file_tok.len() - 1;
    let mut b: Vec<u8> = Vec::with_capacity(8 + 10 * n + 4 * (nf + 1));
    for v in [n as u32, nf as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&ld.kind()[..n]);
    b.extend_from_slice(&ld.flags()[..n]);
    // `lo` is a byte offset, so the file starts are too (the parser finds a token's file by its `lo`).
    for v in [&ld.lo()[..n], &ld.aux()[..n], &ld.file_start[..]] {
        v.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
    }
    std::fs::write(path, b).expect("write");
    println!("{n} tokens, {nf} files -> {path}");
}
