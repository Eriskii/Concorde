use static_assertions::{assert_eq_size, const_assert, const_assert_eq};

const_assert!(std::mem::size_of::<u64>() == 8);
const_assert_eq!(3 + 4, 7);
assert_eq_size!(u32, [u8; 4]);

macro_rules! make_getters {
    ($name:ident { $($field:ident : $ty:ty),* }) => {
        paste::paste! {
            struct $name { $($field: $ty),* }
            impl $name {
                $(fn [<get_ $field>](&self) -> &$ty { &self.$field })*
                $(fn [<set_ $field>](&mut self, v: $ty) { self.$field = v; })*
            }
            const [<$name:upper _FIELDS>]: &[&str] = &[$(stringify!($field)),*];
        }
    };
}

make_getters!(Point { x: i32, y: i32, label: String });

paste::paste! {
    fn [<hello _ world>]() -> &'static str { "hi" }
    #[allow(non_upper_case_globals)]
    const [<LOWER _ CASE:lower>]: u8 = 3;
}

fn main() {
    let mut p = Point { x: 1, y: 2, label: "a".into() };
    p.set_x(10);
    p.set_label("moved".to_string());
    println!("{} {} {} {:?}", p.get_x(), p.get_y(), p.get_label(), POINT_FIELDS);
    println!("{} {}", hello_world(), LOWER_case);
    let v = paste::paste!([<i32>]::MAX);
    println!("{v}");
}
