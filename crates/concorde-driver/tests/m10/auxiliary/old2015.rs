// A 2015-edition library (no `//@ edition`): edition-dependent words as identifiers, `dyn` as a contextual keyword, a
// 2015 path (`::m` crate-relative), and a macro with a `$crate` path used from a 2021 crate. (A bare trait object,
// `Box<Show>`, is not supported yet: the type stage gives it the error type.)
pub fn async(x: u32) -> u32 {
    x + 1
}

pub fn try(x: u32) -> u32 {
    x * 3
}

pub trait Show {
    fn show(&self) -> String;
}

impl Show for u8 {
    fn show(&self) -> String {
        format!("u8:{}", self)
    }
}

pub fn show_all(v: &[Box<dyn Show>]) -> Vec<String> {
    v.iter().map(|s| s.show()).collect()
}

pub mod m {
    pub fn f() -> &'static str {
        ::m::g()
    }
    pub fn g() -> &'static str {
        "2015 path"
    }
}

#[macro_export]
macro_rules! dyn_twice {
    ($e:expr) => {
        $crate::try($e) + $crate::try($e)
    };
}
