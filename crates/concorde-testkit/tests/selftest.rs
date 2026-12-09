//! Self-test of the harness: rustc as the compiler under test must agree with its own cached results.
//! Needs `concorde-testkit fetch && concorde-testkit index`; skips (passes) when the corpus is not there.

use concorde_testkit::{Filter, index, paths, run_differential, rustc};

fn corpus_ready() -> bool {
    let ready = paths::index_path().exists() && paths::rust_tests_dir().join("tests/ui").is_dir();
    if !ready {
        eprintln!("corpus not fetched/indexed; skipping (run `concorde-testkit fetch && concorde-testkit index`)");
    }
    ready
}

#[test]
fn rustc_agrees_with_itself_on_run_pass_sample() {
    if !corpus_ready() {
        return;
    }
    let filter = Filter { limit: Some(40), jobs: 4, compare_stderr: true, ..Default::default() };
    let report = run_differential(rustc::rustc_compile, &filter);
    assert!(report.total() + report.excluded() == 40, "unexpected case count");
    let bad: Vec<_> = report.failures().map(|e| format!("{} [{}] {}", e.id, e.kind, e.detail)).collect();
    assert!(bad.is_empty(), "rustc disagrees with itself: {bad:#?}");
}

#[test]
fn rustc_rejects_what_rustc_rejects() {
    if !corpus_ready() {
        return;
    }
    let filter = Filter {
        modes: vec!["check-fail".into(), "check-pass".into()],
        limit: Some(30),
        jobs: 4,
        ..Default::default()
    };
    let report = run_differential(rustc::rustc_compile, &filter);
    assert_eq!(report.failures().count(), 0, "{:#?}", report.failures().collect::<Vec<_>>());
}

#[test]
fn first_target_set_is_large_and_header_parsing_is_sane() {
    if !corpus_ready() {
        return;
    }
    let cases = index::load_index().expect("index");
    let target = index::first_target_set(&cases);
    assert!(target.len() > 3000, "first target set unexpectedly small: {}", target.len());
    assert!(target.iter().all(|c| c.mode == "run-pass" && c.applicable() && !c.has_aux()));
    // A test known to carry a revision list and per-revision flags.
    assert!(cases.iter().any(|c| c.revision.is_some() && !c.revisions.is_empty()));
}
