// Test attributes through `cfg_attr` (rustc expands it before the `test` attribute runs): an `ignore` and a
// `should_panic` that hold or not, a test made one by `cfg_attr`, and a test fn named by a raw identifier.

#[test]
#[cfg_attr(target_family = "unix", ignore = "not on Unix")]
fn ignored_on_unix() {
    panic!("ignored");
}

#[test]
#[cfg_attr(target_os = "windows", ignore)]
fn runs_here() {}

#[test]
#[cfg_attr(all(unix, target_pointer_width = "64"), should_panic(expected = "wide"))]
fn panics_on_64_bit_unix() {
    panic!("wide pointers");
}

#[cfg_attr(test, test)]
fn made_a_test_by_cfg_attr() {}

#[test]
#[cfg_attr(not(test), should_panic)]
fn not_should_panic() {}

#[test]
fn r#match() {
    println!("a raw name");
    panic!("show the name");
}
