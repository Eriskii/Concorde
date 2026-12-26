use std::path::Path;
use std::process::{Command, Output};

fn check(file: &str) -> Output {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nu/loan-relations");
    Command::new(env!("CARGO_BIN_EXE_concorde"))
        .args(["check", "--edition", "2024", "--error-format=json"])
        .arg(dir.join(file))
        .output()
        .unwrap()
}

#[test]
fn callback_results_and_iterator_items_outlive_temporary_state() {
    for file in ["callback.rs", "iterator.rs", "controls.rs"] {
        let out = check(file);
        assert!(out.status.success(), "{file}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn returned_loans_and_live_iterators_remain_checked() {
    let out = check("reject.rs");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "accepted dangling references");
    for (line, code) in [
        (5, "E0515"), (9, "E0515"), (14, "E0515"), (17, "E0716"), (23, "E0515"),
        (30, "E0515"), (34, "E0515"), (38, "E0515"), (43, "E0499"), (49, "E0502"),
        (57, "E0515"), (62, "E0515"), (66, "E0515"), (70, "E0515"),
    ] {
        let span = format!("\"line_start\":{line},");
        assert!(err.lines().any(|l| l.contains(&span) && l.contains(code)), "missing {code} on line {line}: {err}");
    }
}
