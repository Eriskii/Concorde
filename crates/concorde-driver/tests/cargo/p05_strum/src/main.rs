use strum::{AsRefStr, Display, EnumCount, EnumIter, EnumString, IntoEnumIterator, IntoStaticStr, VariantNames};

#[derive(Debug, Display, EnumString, EnumIter, EnumCount, AsRefStr, IntoStaticStr, VariantNames, Clone, Copy, PartialEq)]
#[strum(serialize_all = "snake_case")]
enum Color {
    Red,
    DarkGreen,
    #[strum(serialize = "b", serialize = "blue")]
    Blue,
    #[strum(to_string = "custom<{0}>")]
    Other(u8),
}

fn main() {
    for c in Color::iter() {
        println!("{c} {:?} {}", c, c.as_ref());
    }
    println!("{}", Color::COUNT);
    println!("{:?}", Color::VARIANTS);
    println!("{:?} {:?} {:?}", "dark_green".parse::<Color>(), "b".parse::<Color>(), "nope".parse::<Color>());
    let s: &'static str = Color::Blue.into();
    println!("{s}");
}
