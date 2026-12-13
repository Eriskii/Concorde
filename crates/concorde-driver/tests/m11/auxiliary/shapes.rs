//@ edition: 2021
// A library the test program links, with tests of its own that the program's harness must not run (they are not
// compiled with `--test`).
pub fn area(w: u32, h: u32) -> u32 {
    w * h
}

#[cfg(test)]
mod tests {
    #[test]
    fn not_run() {
        panic!("a library's own test ran in the program's harness");
    }
}
