//! Lazy modules: recorded without reading, loadable later without disturbing what is already there.

mod support;

use concorde_load::found::mflag;
use support::{assert_equals_one_shot, library, load, loader, normalize};

#[test]
fn lazy_modules_load_on_demand_and_append() {
    let mut ld = load(0, |o| o.lazy = true);
    let eager = load(0, |o| o.lazy = false);
    let lazy = ld.lazy_modules();
    let names: Vec<String> = lazy
        .iter()
        .map(|&m| String::from_utf8_lossy(ld.symbol_text(ld.modules[m as usize].name)).into_owned())
        .collect();
    assert_eq!(names, ["core_arch", "core_simd"]);
    for &m in &lazy {
        let row = &ld.modules[m as usize];
        assert!(row.flags & mflag::LAZY != 0 && row.flags & mflag::LOADED == 0 && row.body_file == u32::MAX);
        assert_eq!(row.crate_id, concorde_load::graph::CORE);
    }
    let (n_files, n_tok, n_nodes) = (ld.n_files(), ld.n_tokens, ld.n_nodes);
    let before = (
        ld.kind().to_vec(),
        ld.lo().to_vec(),
        ld.aux().to_vec(),
        ld.parent().to_vec(),
        ld.payload().to_vec(),
        ld.sym_lo().to_vec(),
    );
    assert!(n_files + 50 <= eager.n_files());

    let l = loader(0);
    let mut added = 0;
    for &m in &lazy {
        let s = ld.load_lazy(&l, m).unwrap();
        assert!(s.files > 0 && s.tokens > 0);
        added += s.files;
        // Loading twice is a no-op.
        assert_eq!(ld.load_lazy(&l, m).unwrap().files, 0);
        let row = &ld.modules[m as usize];
        assert!(row.flags & mflag::LOADED != 0 && row.body_file != u32::MAX);
    }
    assert!(ld.lazy_modules().is_empty());
    assert_eq!(ld.n_files(), n_files + added);
    // Same files as an eager load (in another order), and the earlier prefix is untouched.
    let set = |l: &concorde_load::Loaded| {
        l.files.iter().map(|f| (f.crate_id, normalize(&f.path))).collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(set(&ld), set(&eager));
    assert_eq!(ld.n_files(), eager.n_files());
    assert_eq!(ld.n_tokens, eager.n_tokens);
    assert_eq!(ld.n_nodes, eager.n_nodes);
    assert_eq!(ld.syms.count(), eager.syms.count());
    assert_eq!(before.0, &ld.kind()[..n_tok]);
    assert_eq!(before.1, &ld.lo()[..n_tok]);
    assert_eq!(before.2, &ld.aux()[..n_tok]);
    assert_eq!(before.3, &ld.parent()[..n_nodes]);
    assert_eq!(before.4, &ld.payload()[..n_nodes]);
    // A pre-seeded name that no loaded file mentioned yet (`NONE`) may get its first occurrence from a lazy module.
    for (i, (&b, &a)) in before.5.iter().zip(ld.sym_lo()).enumerate() {
        assert!(b == u32::MAX || b == a, "symbol {i}: span moved from {b} to {a}");
    }
    // And the grown columns are what a one-shot lex and parse of the new file order gives.
    assert_equals_one_shot(&ld);
    let _ = library();
}
