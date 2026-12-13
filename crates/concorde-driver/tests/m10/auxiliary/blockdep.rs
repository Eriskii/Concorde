//@ edition: 2021
pub fn twice(x: u32) -> u32 {
    x * 2
}

pub mod m {
    #[derive(Debug, Default)]
    pub struct S(pub u8);
}

pub trait Named {
    fn name(&self) -> String;
}

impl Named for u8 {
    fn name(&self) -> String {
        format!("u8 {}", self)
    }
}
