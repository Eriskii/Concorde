use std::path::Path;
use std::process::{Command, Output};

fn invoke(file: &str, command: &str, args: &[&str]) -> Output {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nu/matrix");
    Command::new(env!("CARGO_BIN_EXE_concorde"))
        .args([command, "--edition", "2024"])
        .args(args)
        .arg(dir.join(file))
        .output()
        .unwrap()
}

fn check(file: &str) -> Output {
    invoke(file, "check", &[])
}

#[test]
fn projected_bounds_do_not_give_an_unrelated_receiver_a_trait_method() {
    let valid = check("receiver.rs");
    assert!(valid.status.success(), "{}", String::from_utf8_lossy(&valid.stderr));
    let invalid = invoke("receiver.rs", "check", &["--cfg", "invalid"]);
    let err = String::from_utf8_lossy(&invalid.stderr);
    assert!(!invalid.status.success());
    assert!(err.lines().any(|line| line.contains("E0599") && line.contains("sub")), "{err}");
}

#[test]
fn projected_bound_does_not_change_an_unrelated_generic_layout() {
    let valid = invoke("layout.rs", "run", &[]);
    assert!(valid.status.success(), "{}", String::from_utf8_lossy(&valid.stderr));
    let invalid = invoke("layout.rs", "check", &["--cfg", "invalid"]);
    let err = String::from_utf8_lossy(&invalid.stderr);
    assert!(!invalid.status.success());
    assert!(err.lines().any(|line| line.contains("E0599") && line.contains("len")), "{err}");
}

#[test]
fn inherent_paths_normalize_projected_self_arguments() {
    for file in ["min.rs", "controls.rs"] {
        let out = check(file);
        assert!(out.status.success(), "{file}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn projected_self_still_checks_the_item_type_and_rejects_infinite_types() {
    for (file, conflict) in [("mismatch.rs", "f32"), ("recursive.rs", "Vec<")] {
        let out = check(file);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{file} was accepted");
        assert!(err.lines().any(|line| line.contains("E0308") && line.contains(conflict)), "{file}: {err}");
        assert!(!err.contains("`f64` and `f64`"), "{file}: {err}");
    }
}
