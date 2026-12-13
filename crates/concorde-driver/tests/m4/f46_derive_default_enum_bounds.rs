// `derive(Default)` of an enum with a `#[default]` variant bounds no type parameter (rustc's `skip_path_as_bound`):
// `MyOption<NotDefault>: Default` holds (TYPES.md rule 325).
#[derive(Debug, PartialEq)]
struct NotDefault;

#[derive(Debug, Default, PartialEq)]
enum Foo {
    #[default]
    Alpha,
    #[allow(dead_code)]
    Beta(NotDefault),
}

#[derive(Debug, Default)]
enum MyOption<T> {
    #[default]
    None,
    #[allow(dead_code)]
    Some(T),
}

#[derive(Debug, Default)]
struct Plain<T> {
    t: T,
}

fn main() {
    println!("{:?}", Foo::default());
    println!("{:?}", MyOption::<NotDefault>::default());
    println!("{:?}", Plain::<u8>::default());
}
