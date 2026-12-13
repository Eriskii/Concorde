// Exported macros: `$crate` paths to public and hidden items, a macro calling another exported macro, a macro
// defining items in the caller's crate, a recursive macro, and a non-exported helper macro used inside the crate.
#[doc(hidden)]
pub fn __secret(x: u32) -> u32 {
    x * 10 + 7
}

pub fn twice(x: u32) -> u32 {
    x * 2
}

macro_rules! local_only {
    ($e:expr) => {
        $e + 1
    };
}

pub fn uses_local() -> u32 {
    local_only!(41)
}

#[macro_export]
macro_rules! secret {
    ($e:expr) => {
        $crate::__secret($e)
    };
}

#[macro_export]
macro_rules! twice_secret {
    ($e:expr) => {
        $crate::twice(secret!($e))
    };
}

#[macro_export]
macro_rules! make_struct {
    ($name:ident { $($f:ident : $t:ty),* }) => {
        #[derive(Debug, Default)]
        pub struct $name { $(pub $f: $t),* }
        impl $name {
            pub fn fields() -> Vec<&'static str> { vec![$(stringify!($f)),*] }
        }
    };
}

#[macro_export]
macro_rules! count {
    () => { 0usize };
    ($x:tt $($rest:tt)*) => { 1usize + $crate::count!($($rest)*) };
}

#[macro_export]
macro_rules! vec_of_strings {
    ($($s:expr),* $(,)?) => {
        {
            let mut v = ::std::vec::Vec::new();
            $(v.push(::std::string::String::from($s));)*
            v
        }
    };
}
