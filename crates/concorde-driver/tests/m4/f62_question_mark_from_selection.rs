// `missing_field("x")?` in a fn returning `Result<_, M::Error>`: the operand's unknown error type is decided by the
// selection of `M::Error: From<?E>` (`impl<T> From<T> for T`), as rustc's `FromResidual` impl for `Result` does
// (serde's derived `visit_map`: "layout of Result<i32, _>").
use std::fmt::Display;
trait Error: Sized + Display { fn custom(s: &str) -> Self; }
#[derive(Debug)]
struct E1(String);
impl Display for E1 { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "E1({})", self.0) } }
impl Error for E1 { fn custom(s: &str) -> Self { E1(s.to_string()) } }
trait Access { type Error: Error; fn next(&mut self) -> Option<i32>; }
struct A(Vec<i32>);
impl Access for A { type Error = E1; fn next(&mut self) -> Option<i32> { self.0.pop() } }

fn missing_field<V: Default, E: Error>(field: &'static str) -> Result<V, E> {
    if field == "x" { Ok(V::default()) } else { Err(E::custom(field)) }
}

fn visit<M: Access>(mut m: M) -> Result<(i32, i32), M::Error> {
    let a = match m.next() { Some(v) => v, None => missing_field("x")? };
    let b = match m.next() { Some(v) => v, None => missing_field("y")? };
    Ok((a, b))
}

fn main() {
    println!("{:?}", visit(A(vec![1, 2])).map_err(|e| e.to_string()));
    println!("{:?}", visit(A(vec![])).map_err(|e| e.to_string()));
}
