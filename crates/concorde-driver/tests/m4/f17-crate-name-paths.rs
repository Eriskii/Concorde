// The crate name rustc derives from a file name with `-` in it (`f17_crate_name_paths`), as `module_path!` and
// `type_name` show it, and `file!` as the file was named on the command line, the same as a `#[track_caller]`
// location's file.
mod inner {
    pub fn path() -> &'static str {
        module_path!()
    }
    pub struct S<T>(pub T);
}

#[track_caller]
fn here() -> &'static std::panic::Location<'static> {
    std::panic::Location::caller()
}

fn main() {
    println!("{}", module_path!());
    println!("{}", inner::path());
    println!("{}", std::any::type_name::<inner::S<u8>>());
    println!("{}", file!());
    let l = here();
    println!("{} {} {}", l.file() == file!(), l.line(), l.column());
}
