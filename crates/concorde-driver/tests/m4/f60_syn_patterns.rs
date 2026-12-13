// What syn needed beyond its macros' doc comments:
// - `_ = place;` (syn's `parenthesized!` writes `_ = $content;`) moves nothing out of the place: rustc's `let _ =
//   place;`. The place was moved into a temporary and dropped, so its `Drop` ran early (syn's group buffers then
//   reported "unexpected token" for every group).
// - `<dyn IterTrait<'a, T> as Iterator>::Item` is the binding of a supertrait bound of the object's trait
//   (`trait IterTrait<'a, T>: Iterator<Item = &'a T>`, syn's `punctuated::Iter`): it stayed a rigid projection.
// - A builtin called by a path inside `concat!` (`$crate::__private::stringify!(..)`, syn's `custom_keyword!`) is that
//   builtin: only a bare name was recognized ("unexpanded macro").
struct D(&'static str);
impl Drop for D {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}

trait IterTrait<'a, T: 'a>: Iterator<Item = &'a T> {}
impl<'a, T: 'a, I: Iterator<Item = &'a T>> IterTrait<'a, T> for I {}

fn first<'a>(it: &mut dyn IterTrait<'a, u32>) -> Option<u32> {
    it.next().copied()
}

fn boxed(v: &[u32]) -> Box<dyn IterTrait<'_, u32> + '_> {
    Box::new(v.iter())
}

mod __private {
    pub use core::concat;
    pub use core::stringify;
}

macro_rules! keyword {
    ($ident:ident) => {
        fn $ident() -> &'static str {
            crate::__private::concat!("`", crate::__private::stringify!($ident), "`")
        }
    };
}
keyword!(transparent);

fn main() {
    let d = D("place");
    _ = d;
    println!("after `_ = d`: {}", d.0);
    let t = (D("t0"), D("t1"));
    (_, _) = t;
    println!("after `(_, _) = t`: {}", t.1 .0);
    let v = [1u32, 2, 3];
    _ = v[2];
    _ = D("temporary");
    println!("after temporary");
    let mut it = v.iter();
    println!("{:?} {:?}", first(&mut it), boxed(&v).map(|x| x * 10).collect::<Vec<_>>());
    println!("{}", transparent());
}
