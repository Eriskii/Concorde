use std::env;
use std::fs;
use std::path::Path;

fn main() {
    let out = env::var("OUT_DIR").unwrap();
    let out = Path::new(&out);
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let ptr = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap();
    let pkg = env::var("CARGO_PKG_NAME").unwrap();
    let mut primes = vec![];
    let mut n = 2u32;
    while primes.len() < 100 {
        if primes.iter().all(|p| n % p != 0) {
            primes.push(n);
        }
        n += 1;
    }
    let squares: Vec<String> = (0..20u64).map(|i| (i * i).to_string()).collect();
    let code = format!(
        "mod generated {{\n    pub const SQUARES: [u64; 20] = [{}];\n    pub fn describe() -> String {{\n        \
         format!(\"generated for {} ({}-bit) by {}\")\n    }}\n}}\n",
        squares.join(", "),
        os,
        ptr,
        pkg
    );
    fs::write(out.join("generated.rs"), code).unwrap();
    let list: Vec<String> = primes.iter().map(|p| p.to_string()).collect();
    fs::write(out.join("primes.in"), format!("&[{}]", list.join(", "))).unwrap();
    fs::write(out.join("note.txt"), "a note written by build.rs\n").unwrap();
    println!("cargo:rustc-check-cfg=cfg(build_script_ran)");
    println!("cargo:rustc-cfg=build_script_ran");
    println!("cargo:rustc-env=BUILD_GREETING=hello from build.rs (profile {})", env::var("PROFILE").unwrap());
    println!("cargo:rerun-if-changed=build.rs");
}
