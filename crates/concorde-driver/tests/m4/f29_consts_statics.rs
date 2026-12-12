// Consts and statics as rustc evaluates them: a static's initializer runs after those of the statics it reads;
// `&CONST[i]` points into a promoted copy of the array; `&(3 + N)` is promoted; a promoted zero-sized value's address
// is its alignment; `size_of` of a type of 4 GiB or more; a signed discriminant widens with its sign; `[C as T; 0]`
// of a constant drops nothing.
use std::mem::size_of;

static A: usize = 42;
static B: usize = A + 1;
static C: &usize = &B;
static D: [usize; 2] = [B, A];

const NUMS: [u32; 3] = [7, 8, 9];

fn nth(i: usize) -> &'static u32 {
    &NUMS[i]
}

fn plus<const N: usize>() -> &'static usize {
    &(3 + N)
}

#[repr(align(4))]
struct Al;

#[derive(Clone, Copy)]
enum Neg {
    One = -1,
}

struct Loud(u8);
impl Drop for Loud {
    fn drop(&mut self) {
        println!("drop {}", self.0);
    }
}
const L: Loud = Loud(1);

fn main() {
    println!("{} {} {} {:?}", A, B, *C, D);
    println!("{} {}", nth(2), nth(0));
    println!("{}", plus::<13>());
    let unit: &'static () = &();
    let al: &'static Al = &Al;
    let empty: &'static [u32] = &[];
    println!("{} {} {}", unit as *const () as usize, al as *const Al as usize, empty.as_ptr() as usize);
    println!("{} {}", size_of::<[u8; 1 << 33]>(), size_of::<[u16; (1 << 40) + 1]>());
    let n = Neg::One;
    println!("{} {} {}", n as i8, n as i64, n as i128);
    let _a: [Loud; 0] = [L; 0];
    println!("end");
}
