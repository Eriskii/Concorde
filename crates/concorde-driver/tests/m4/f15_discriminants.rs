// Enum discriminants written as expressions: another variant cast (`Foo::X as isize - 3`), `!0 as u8`, integer
// limits (`u64::MAX as i128 + 1`), negative literals with a suffix, `|` of a cast variant.
#[derive(Clone, Copy)]
enum Foo {
    X = 42,
    Y = Foo::X as isize - 3,
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum E2 {
    A = 2,
    Max = !0 as u8,
    B = 1,
}

#[repr(i8)]
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum E3 {
    Pos = 2,
    Neg = -1_i8,
}

#[repr(i128)]
#[derive(Clone, Copy)]
enum Wide {
    Zero = 0,
    Big = u64::MAX as i128 + 1,
    Neg = -1,
}

#[repr(u32)]
enum T {
    A = 0x1FFF0u32 | (Foo::X as u32),
}

fn main() {
    println!("{} {}", Foo::X as isize, Foo::Y as isize);
    println!("{} {} {}", E2::A as u8, E2::Max as u8, E2::B as u8);
    println!("{} {}", E3::Neg as i8, E3::Neg < E3::Pos);
    println!("{} {} {}", Wide::Zero as i128, Wide::Big as i128, Wide::Neg as i128);
    println!("{}", T::A as u32);
}
