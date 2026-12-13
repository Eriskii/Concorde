// The libtest harness (`--test`): passing, failing (its captured output printed under `failures:`), ignored (with and
// without a reason), `should_panic` (with and without an expected message) and `Result`-returning tests; the
// summary line and the exit status (101 when a test fails).

#[test]
fn adds() {
    assert_eq!(1 + 1, 2);
}

#[test]
fn fails_with_output() {
    println!("printed before the failure");
    let v = vec![1, 2, 3];
    assert_eq!(v.len(), 4, "the vector has {} elements", v.len());
}

#[test]
#[ignore]
fn ignored_plain() {
    panic!("never runs");
}

#[test]
#[ignore = "not ready"]
fn ignored_with_reason() {}

#[test]
#[should_panic]
fn panics() {
    let v: Vec<u8> = Vec::new();
    let _ = v[3];
}

#[test]
#[should_panic(expected = "divide")]
fn panics_with_message() {
    let d = std::hint::black_box(0);
    let _ = 10 / d;
}

#[test]
fn ok_result() -> Result<(), String> {
    let n: i32 = "42".parse().map_err(|e| format!("{e:?}"))?;
    assert_eq!(n, 42);
    Ok(())
}

#[test]
fn err_result() -> Result<(), std::num::ParseIntError> {
    let _n: i32 = "forty-two".parse()?;
    Ok(())
}
