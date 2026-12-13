//@ edition: 2021
// serde_core's shape: the crate root's items come from a `macro_rules!` of a `#[macro_use]` module.
#[macro_use]
mod crate_root {
    macro_rules! crate_root {
        () => {
            pub mod ser {
                pub trait Serializer {
                    type Ok;
                    fn emit(self, s: &str) -> Self::Ok;
                }
                pub trait Serialize {
                    fn serialize<S: Serializer>(&self, s: S) -> S::Ok;
                }
                impl Serialize for u32 {
                    fn serialize<S: Serializer>(&self, s: S) -> S::Ok {
                        s.emit(&self.to_string())
                    }
                }
                impl Serialize for str {
                    fn serialize<S: Serializer>(&self, s: S) -> S::Ok {
                        s.emit(self)
                    }
                }
                impl<T: Serialize> Serialize for Vec<T> {
                    fn serialize<S: Serializer>(&self, s: S) -> S::Ok {
                        let _ = self.len();
                        match self.first() {
                            Some(x) => x.serialize(s),
                            None => s.emit("[]"),
                        }
                    }
                }
            }
            pub use crate::ser::{Serialize, Serializer};
        };
    }
}
crate_root!();
