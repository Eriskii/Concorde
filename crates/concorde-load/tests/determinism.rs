//! Same input, same output: every column and table must be identical across runs and thread counts.

mod support;

use support::{digest, library, loader};

#[test]
fn identical_across_runs_and_thread_counts() {
    let mut seen = Vec::new();
    for doc_includes in [false, true] {
        let mut digests = Vec::new();
        for threads in [1, 2, 4, 8, 12, 17, 8] {
            let mut opts = concorde_load::LoadOptions::new(library());
            opts.doc_includes = doc_includes;
            let ld = loader(threads).load(opts).unwrap();
            digests.push((threads, digest(&ld)));
        }
        assert!(digests.iter().all(|d| d.1 == digests[0].1), "doc_includes={doc_includes}: digests differ: {digests:x?}");
        seen.push(digests[0].1);
    }
    assert_ne!(seen[0], seen[1]);
}
