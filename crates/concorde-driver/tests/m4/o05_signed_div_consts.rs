// Signed division and remainder by constants of both signs at every width (ARM64 divided i8 and i16 by 255 for -1).
use std::hint::black_box as bb;
macro_rules! t { ($($t:ident)*) => { $( {
    #[inline(never)] fn d(x: $t) -> [$t; 14] { [x / -1, x / 1, x / 2, x / -2, x / 3, x / -3, x / 7, x / -7, x / 64, x / -64, x / 100, x / -100, x / $t::MAX, x / $t::MIN] }
    #[inline(never)] fn r(x: $t) -> [$t; 14] { [x % -1, x % 1, x % 2, x % -2, x % 3, x % -3, x % 7, x % -7, x % 64, x % -64, x % 100, x % -100, x % $t::MAX, x % $t::MIN] }
    for x in [0 as $t, 1, -1, 2, -2, 3, -3, 63, 64, 65, -63, -64, -65, 99, 100, 101, -99, -100, -101, $t::MAX, $t::MIN + 1, $t::MAX - 1] { println!("{} {x} {:?} {:?}", stringify!($t), d(bb(x)), r(bb(x))); }
} )* } }
fn main() {
    t!(i8 i16 i32 i64 i128 isize);
}
