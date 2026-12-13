// A pattern under a peeled reference waits for the type it matches (rustc resolves it structurally at every peel):
// `match it.peek() { Some(E::A(_)) => .. }` on a `peekable()` of `map(|f| &f.m)` made the closure's return type `E`
// instead of `&E` (thiserror's `fields_pat` took the `Named` arm for a tuple variant and crashed); and the closure's
// return type, decided in phase 1, comes before patterns of an unknown type (`it.next()` against `Some(E::A(_))`).
enum E { A(u8), B(u16) }
struct F { m: E }
fn k1(v: &[F]) -> &'static str {
    let mut it = v.iter().map(|f| &f.m).peekable();
    match it.peek() { Some(E::A(_)) => "a", Some(E::B(_)) => "b", None => "none" }
}
fn k1a(v: &[F]) -> &'static str {
    let mut it = v.iter().map(|f| &f.m).peekable();
    let p = it.peek();
    match p { Some(E::A(_)) => "a", Some(E::B(_)) => "b", None => "none" }
}
fn k1b(v: &[F]) -> &'static str {
    let mut it = v.iter().map(|f: &F| -> &E { &f.m }).peekable();
    match it.peek() { Some(E::A(_)) => "a", Some(E::B(_)) => "b", None => "none" }
}
fn k1c(v: &[F]) -> &'static str {
    let mut it = v.iter().map(|f| &f.m).peekable();
    match it.peek() { Some(&&E::A(_)) => "a", Some(_) => "b", None => "none" }
}
fn k3(v: &[F]) -> &'static str {
    let mut it = v.iter().map(|f| &f.m);
    match it.next() { Some(E::A(_)) => "a", Some(E::B(_)) => "b", None => "none" }
}
pub enum Inner { A(String), B(u8) }
pub struct Index { pub index: u32, pub span: u64 }
pub enum Member { Named(Inner), Unnamed(Index) }
pub struct Field { pub a: u64, pub member: Member, pub b: u8 }
fn fields_pat(fields: &[Field]) -> String {
    let mut members = fields.iter().map(|f| &f.member).peekable();
    match members.peek() {
        Some(Member::Named(_)) => format!("named {}", fields.len()),
        Some(Member::Unnamed(_)) => {
            let v: Vec<String> = members
                .map(|m| match m {
                    Member::Unnamed(i) => format!("_{}/{}", i.index, i.span),
                    Member::Named(_) => unreachable!(),
                })
                .collect();
            v.join(",")
        }
        None => "none".to_string(),
    }
}
fn main() {
    let v = vec![F { m: E::B(1) }, F { m: E::A(2) }];
    println!("{} {} {} {} {}", k1(&v), k1a(&v), k1b(&v), k1c(&v), k3(&v));
    let w = vec![F { m: E::A(1) }];
    println!("{} {} {} {} {}", k1(&w), k1a(&w), k1b(&w), k1c(&w), k3(&w));
    println!("{} {}", k1(&[]), k3(&[]));
    let f = vec![
        Field { a: 1, member: Member::Unnamed(Index { index: 0, span: 5 }), b: 2 },
        Field { a: 1, member: Member::Unnamed(Index { index: 1, span: 6 }), b: 2 },
    ];
    let g = vec![Field { a: 1, member: Member::Named(Inner::A("x".into())), b: 2 }];
    let h = vec![Field { a: 1, member: Member::Named(Inner::B(3)), b: 2 }];
    println!("{} | {} | {} | {}", fields_pat(&f), fields_pat(&g), fields_pat(&h), fields_pat(&[]));
    let _ = (f[0].a, f[0].b);
}
