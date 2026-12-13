//@ aux-crate: shapes=shapes.rs
// A test program that links a library (`cargo test` of a crate with dependencies): the harness is the program's, its
// tests are the program's (not the library's, which is compiled without `--test`).

#[test]
fn uses_the_library() {
    assert_eq!(shapes::area(3, 4), 12);
}

#[test]
fn fails() {
    assert_eq!(shapes::area(2, 2), 5, "wrong area");
}

mod nested {
    #[test]
    fn also_runs() {
        assert!(shapes::area(0, 9) == 0);
    }
}
