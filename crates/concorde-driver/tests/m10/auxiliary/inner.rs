// The innermost library: re-exported by `outer`.
pub mod deep {
    pub fn depth() -> u32 {
        3
    }
    pub struct Token(pub u8);
}

pub enum Mode {
    Fast,
    Slow,
}

pub fn which(m: &Mode) -> &'static str {
    match m {
        Mode::Fast => "fast",
        Mode::Slow => "slow",
    }
}
