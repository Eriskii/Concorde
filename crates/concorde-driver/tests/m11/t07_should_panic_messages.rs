// What libtest reports when a `should_panic` test panics with another message (the expected and the actual message
// under `failures:`); `assert!` messages with formatting, and a panic with a non-string payload. (A `should_panic`
// test that does not panic is left out: libtest's report of it, `if .. { &format!(..) } else { "" }`, is mistyped by
// the checker, which takes the first arm's `String` for `str`, and the binary crashes; concorde-expand's EXPAND.md,
// "Test harness". Nor one expecting a message that panics with a non-string payload: libtest prints the payload's
// `TypeId`, whose value is the compiler's own hash.)

#[test]
#[should_panic(expected = "right one")]
fn wrong_message() {
    panic!("the wrong one");
}

#[test]
#[should_panic = "string form"]
fn string_form() {
    panic!("the string form works");
}

#[test]
#[should_panic(expected = "value 3")]
fn formatted() {
    let x = 3;
    assert!(x < 2, "value {} too big", x);
}

#[test]
fn non_string_payload() {
    std::panic::panic_any(17u32);
}
