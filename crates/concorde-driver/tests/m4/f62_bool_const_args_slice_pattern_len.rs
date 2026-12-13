// What thiserror's derive (quote 1.0.47) needed:
// - Impls told apart by a `bool` const argument (quote's `HasIterator<false> | HasIterator<true>` in every
//   repetition): a body path's `false` / `{ true }` was an anonymous const that matched every impl, and lowering's
//   value of a const item was a `usize`, unlike the header's `bool` (`cannot resolve BitOr::bitor`).
// - The array length a slice pattern gives a callee's `const N` (`tokens.last_chunk()` against `Some([a, b])`).
use std::ops::BitOr;

pub struct Has<const B: bool>;
impl BitOr<Has<false>> for Has<false> {
    type Output = Has<false>;
    fn bitor(self, _: Has<false>) -> Has<false> { Has::<false> }
}
impl BitOr<Has<false>> for Has<true> {
    type Output = Has<true>;
    fn bitor(self, _: Has<false>) -> Has<true> { Has::<true> }
}
impl BitOr<Has<true>> for Has<false> {
    type Output = Has<true>;
    fn bitor(self, _: Has<true>) -> Has<true> { Has::<true> }
}
impl BitOr<Has<true>> for Has<true> {
    type Output = Has<true>;
    fn bitor(self, _: Has<true>) -> Has<true> { Has::<true> }
}
pub trait Check<const B: bool>: Sized {
    fn check(self) -> &'static str { "checked" }
}
impl Check<true> for Has<true> {}

trait Name { fn name(&self) -> &'static str; }
impl Name for Has<false> { fn name(&self) -> &'static str { "no" } }
impl Name for Has<true> { fn name(&self) -> &'static str { "yes" } }

// (A const item as the argument is not evaluated by the checker yet: `Has::<F> | Has::<T>` would be ambiguous.)
const F: bool = false;
const T: bool = true;

fn tn<X>(_: &X) -> &'static str { std::any::type_name::<X>() }

#[derive(Debug)]
enum Tok { P(char), I(u32) }

fn follows_path_sep(tokens: &[Tok]) -> bool {
    matches!(tokens.last_chunk(), Some([Tok::P(p), Tok::P(q)]) if *p == ':' && *q == ':')
}

fn main() {
    let h = Has::<false>;
    let h = h | Has::<false>;
    println!("{} {}", h.name(), tn(&h));
    let h = h | Has::<true>;
    println!("{} {} {}", h.name(), <_ as Check<true>>::check(h), tn(&Has::<true>));
    let g = Has::<{ false }> | Has::<{ true }>;
    println!("{} {} {}", g.name(), tn(&g), tn(&Has::<F>));
    let z = Has::<{ false }> | Has::<false>;
    println!("{} {}", z.name(), tn(&[Has::<T>]));

    let v = vec![1u8, 2, 3];
    if let Some([a, b]) = v.last_chunk() {
        println!("{a} {b}");
    }
    let s: &[u32] = &[5, 6, 7, 8];
    match s.first_chunk() {
        Some([x, y, z]) => println!("{x} {y} {z}"),
        None => println!("none"),
    }
    let t = vec![Tok::I(1), Tok::P(':'), Tok::P(':')];
    println!("{} {} {:?}", follows_path_sep(&t), follows_path_sep(&t[..2]), t[0]);
    let [p, q] = *s.last_chunk().unwrap();
    println!("{p} {q}");
    if let Some(([h], rest)) = s.split_first_chunk() {
        println!("{h} {rest:?}");
    }
}
