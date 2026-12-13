//@ proc-macro: literals.rs
// `proc_macro::Literal`: constructors (suffixed, unsuffixed, escapes), `from_str`, and literals of the input.
extern crate literals;
use literals::{literal_kinds, literal_texts, literal_values};

fn main() {
    for t in literal_texts!() {
        println!("{}", t);
    }
    let v = literal_values!();
    println!("{:?}", v);
    println!("{}", literal_kinds!(1 2u8 3.0 4e5 0x1F 'c' b'd' "s" b"bs" r#"raw"# br"rb" c"cs" 5_i64));
}
