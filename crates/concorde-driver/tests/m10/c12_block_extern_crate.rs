//@ edition: 2021
//@ aux-crate: blockdep=blockdep.rs
// `extern crate` in blocks, as serde_derive's output writes it (`const _: () = { extern crate serde as _serde; impl
// _serde::Serialize for .. }`): the name is bound in that block only, to the crate's root; `extern crate self as me;`
// names the program's own crate.
pub struct Wrapper(u32);

const _: () = {
    extern crate blockdep as _dep;

    impl Wrapper {
        pub fn doubled(&self) -> u32 {
            _dep::twice(self.0)
        }
    }

    impl _dep::Named for Wrapper {
        fn name(&self) -> String {
            format!("wrapper {}", _dep::twice(self.0))
        }
    }
};

pub mod m {
    pub fn free() -> &'static str {
        "free"
    }
}

fn main() {
    extern crate blockdep as d;
    use blockdep::Named;
    println!("{} {} {:?}", d::twice(21), 7u8.name(), d::m::S::default());
    println!("{} {}", Wrapper(5).doubled(), Wrapper(6).name());
    {
        extern crate self as me;
        println!("{}", me::m::free());
    }
}
