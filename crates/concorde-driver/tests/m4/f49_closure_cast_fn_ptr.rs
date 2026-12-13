// A closure cast to a fn pointer is a coercion of the operand (TYPES.md rule 339): its inputs come from the pointer's
// (`(|x| x * 2) as fn(u32) -> u32`), also through `impl Into<fn(..)>` (tests/ui issue-51185: "cast source").
fn foo() -> impl Into<for<'a> fn(&'a u32) -> u32> {
    (|x: &u32| *x + 1) as for<'a> fn(&'a u32) -> u32
}

fn main() {
    let f = (|x| x * 2) as fn(u32) -> u32;
    println!("{}", f(21));
    let g: fn(&u32) -> u32 = foo().into();
    println!("{}", g(&41));
    let table = [(|a, b| a + b) as fn(i64, i64) -> i64, |a, b| a - b];
    println!("{} {}", table[0](5, 3), table[1](5, 3));
}
