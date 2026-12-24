//! Writes code for `main.rs`, and tells it things in each of the ways cargo has.
use std::cell::Cell;
use std::{env, fs, path::Path};

thread_local!(static LINES: Cell<usize> = const { Cell::new(0) });

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(from_script)");
    println!("cargo::rustc-cfg=from_script");
    println!("cargo::rustc-env=SCRIPT_SAYS=hello from the script");
    let mut code = String::from("pub const SQUARES: &[(u32, &str)] = &[\n");
    for i in 0..5u32 {
        code += &format!("    ({}, {:?}),\n", i * i, format!("{i} squared"));
        LINES.set(LINES.get() + 1);
    }
    code += &format!("];\npub const LINES: usize = {};\n", LINES.get());
    fs::write(Path::new(&env::var("OUT_DIR").unwrap()).join("squares.rs"), code).unwrap();
}
