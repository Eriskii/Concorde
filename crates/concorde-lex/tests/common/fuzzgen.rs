//! The fuzz corpus generator shared by the GPU-vs-oracle fuzz test and the CPU-vs-GPU tests: random token soup built
//! from fragments that stress strings, raw strings, comments, chars, lifetimes, numbers and Unicode.

pub const FRAGMENTS: &[&str] = &[
    "\"", "'", "\\", "#", "##", "r#\"", "r\"", "r##\"", "\"#", "\"##", "/*", "*/", "//", "///", "//!", "/**", "/*!",
    "\n", "\n\n", " ", "\t", "\r\n", "b'", "b\"", "br\"", "br#\"", "c\"", "cr#\"", "r#", "r#a", "'a", "'r#a", "'\\n'",
    "'x'", "0x", "0b", "0o", "1.", ".", "..", "e", "E", "+", "-", "1e", "1", "0", "_", "x", "foo", "é", "日", "😀",
    "\u{2028}", "\u{85}", "\u{a0}", "(", ")", "[", "]", "{", "}", ";", ",", ":", "=", "<", ">", "!", "&", "|", "*",
    "/", "%", "^", "~", "?", "@", "$", "`", "#!", "u8", "f32", "\u{feff}", "\0", "\u{7f}", "'\n'", "\\\n", "\"\\\"",
    "'\\'", "//\n", "/*\n*/",
];

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub fn random_file(rng: &mut Rng) -> String {
    let n = 1 + rng.below(120);
    let mut s = String::new();
    // A per-file bias towards a few fragments makes long coherent constructs more likely.
    let favourites: Vec<&str> = (0..4).map(|_| FRAGMENTS[rng.below(FRAGMENTS.len())]).collect();
    for _ in 0..n {
        if rng.below(3) == 0 {
            s.push_str(favourites[rng.below(4)]);
        } else {
            s.push_str(FRAGMENTS[rng.below(FRAGMENTS.len())]);
        }
        if rng.below(8) == 0 {
            s.push_str(&"x".repeat(rng.below(30)));
        }
    }
    s
}
