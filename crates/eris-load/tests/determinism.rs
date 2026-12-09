//! Same input, same output: every column and table must be identical across runs and thread counts.

mod support;

use eris_load::Loaded;
use support::{library, loader};

struct Fnv(u64);

impl Fnv {
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn words(&mut self, w: &[u32]) {
        self.bytes(unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), w.len() * 4) });
    }
}

/// Digest of everything a load produces except timings.
fn digest(ld: &Loaded) -> u64 {
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.bytes(ld.src());
    for c in [ld.kind(), ld.flags(), ld.class(), ld.strip(), ld.mark()] {
        h.bytes(c);
    }
    for w in [
        ld.lo(),
        ld.hi(),
        ld.aux(),
        ld.tree_match(),
        ld.head(),
        ld.parent(),
        ld.size(),
        ld.tok_lo(),
        ld.tok_hi(),
        ld.payload(),
        ld.sym_lo(),
        ld.sym_hi(),
        &ld.file_start,
        &ld.file_tok,
        &ld.file_node,
        &ld.file_err,
    ] {
        h.words(w);
    }
    for f in &ld.files {
        h.bytes(f.path.to_string_lossy().as_bytes());
        h.words(&[f.crate_id as u32, f.kind as u32, f.module, f.includer, f.level as u32]);
    }
    for m in &ld.modules {
        h.words(&[
            m.crate_id as u32,
            m.parent,
            m.name,
            m.decl_file,
            m.decl_node,
            m.decl_tok,
            m.body_file,
            m.flags as u32,
        ]);
    }
    for b in &ld.branches {
        h.words(&[b.call_node, b.tok_lo, b.tok_hi]);
    }
    for d in &ld.data {
        h.bytes(&d.bytes);
    }
    h.0
}

#[test]
fn identical_across_runs_and_thread_counts() {
    let mut seen = Vec::new();
    for lazy in [true, false] {
        let mut digests = Vec::new();
        for threads in [1, 2, 4, 8, 12, 17, 8] {
            let mut opts = eris_load::LoadOptions::new(library());
            opts.lazy = lazy;
            opts.doc_includes = !lazy;
            let ld = loader(threads).load(opts).unwrap();
            digests.push((threads, digest(&ld)));
        }
        assert!(digests.iter().all(|d| d.1 == digests[0].1), "lazy={lazy}: digests differ: {digests:x?}");
        seen.push(digests[0].1);
    }
    assert_ne!(seen[0], seen[1]);
}
