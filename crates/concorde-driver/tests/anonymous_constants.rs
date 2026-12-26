//! Unit/scalar initializer may depend on instance.
use std::path::Path;
use std::process::Command;

fn fixture(name: &str) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_concorde"));
    cmd.args(["run", "--in-memory", "--edition", "2024"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nu").join(name));
    cmd
}

#[test]
fn generic_layout_uses_opaque_builtin_inputs() {
    let result = fixture("offset/main.rs").output().unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
}

#[test]
fn panic_in_a_required_constant_fails_at_compile_time() {
    for file in ["const-panic/main.rs", "const-panic/delayed.rs", "const-panic/unit.rs"] {
        let valid = fixture(file).output().unwrap();
        assert!(valid.status.success(), "{file}: {}", String::from_utf8_lossy(&valid.stderr));
        let invalid = fixture(file).args(["--cfg", "bad"]).output().unwrap();
        let err = String::from_utf8_lossy(&invalid.stderr);
        assert!(!invalid.status.success() && err.contains("const eval: the evaluation panicked"), "{file}: {err}");
    }
}
