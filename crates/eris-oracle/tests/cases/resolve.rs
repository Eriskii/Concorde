// Name resolution: modules, renaming and glob imports, re-export chains, prelude, locals, assoc paths.
mod shapes {
    pub mod circle {
        pub struct Circle(pub f64);
        pub fn unit() -> Circle {
            Circle(1.0)
        }
    }
    pub use self::circle::Circle as Round;
    pub use self::circle::*;
}

mod prelude_like {
    pub use crate::shapes::Round as Disc;
}

use prelude_like::Disc;
use shapes::circle::unit as make_unit;
use std::collections::BTreeMap;

enum Kind {
    A,
    B(u8),
}

impl Kind {
    fn id(&self) -> u8 {
        match self {
            Self::A => 0,
            Kind::B(n) => *n,
        }
    }
}

fn main() {
    let c: Disc = make_unit();
    let c = c.0 + 1.0;
    let mut m: BTreeMap<u8, Vec<Option<u8>>> = BTreeMap::new();
    m.insert(Kind::B(3).id(), Vec::<Option<u8>>::new());
    println!("{c} {}", m.len() + Kind::A.id() as usize);
}
