//@ proc-macro: syntax_only.rs
//@ edition: 2021
// `unsafe mod`, and `mod name;` without a file, as an attribute macro's input: parsed, never loaded, consumed.
#[syntax_only::module_names]
unsafe mod outer {
    pub unsafe mod inner;
    mod other {}
}

fn main() {
    println!("{}", MODULES);
}
