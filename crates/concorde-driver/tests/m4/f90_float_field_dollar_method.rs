// A tuple field followed by a method or field a macro variable names (`self.0.$method(o)`): before the `$` the lexer
// makes `0.` a float, as rustc's does, and the parser read it as two tuple fields (ordered-float's `impl_not_nan_binop!`:
// "unbalanced or unexpected delimiter").
struct W(f64, (u8, u8), Inner);
struct Inner {
    v: Vec<u32>,
}
macro_rules! m {
    ($method:ident, $field:ident) => {
        impl W {
            fn go(&self, o: f64) -> f64 {
                self.0.$method(o)
            }
            fn len(&self) -> usize {
                self.2.$field.len() + self.1.0.$method(1) as usize
            }
        }
    };
}
m!(max, v);
fn main() {
    let w = W(1.5, (3, 4), Inner { v: vec![1, 2] });
    println!("{} {} {}", w.go(2.0), w.1.1, w.len());
}
