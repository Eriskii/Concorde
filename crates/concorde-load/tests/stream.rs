//! The streaming loader against the level-by-level one: every column and table must be identical, on the std graph
//! and on user trees that stress discovery on tokens, and a tree whose discovery on tokens is wrong must make the
//! streaming load fall back (not load a file rustc would not).

mod support;

use concorde_load::{LoadOptions, Loaded, UserCrate};
use std::path::Path;
use support::{crash_report, digest, first_difference, library, loader, scratch};

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn std_opts(doc_includes: bool) -> LoadOptions {
    let mut o = LoadOptions::new(library());
    o.doc_includes = doc_includes;
    o
}

fn both(threads: usize, mk: impl Fn() -> LoadOptions) -> (Loaded, Loaded) {
    let mut a = mk();
    a.stream = true;
    let mut b = mk();
    b.stream = false;
    (loader(threads).load(a).unwrap(), loader(threads).load(b).unwrap())
}

#[test]
fn std_graph_loads_the_same_both_ways() {
    crash_report();
    for doc_includes in [false, true] {
        let (s, l) = both(8, || std_opts(doc_includes));
        assert!(s.stats.stream.is_some(), "doc_includes={doc_includes}: the streaming load fell back");
        assert!(l.stats.stream.is_none());
        assert_eq!(first_difference(&s, &l), None, "doc_includes={doc_includes}");
        assert_eq!(digest(&s), digest(&l), "doc_includes={doc_includes}");
        // Same tables, not just the same digest.
        assert_eq!(s.file_start, l.file_start);
        assert_eq!(s.modules.len(), l.modules.len());
        assert_eq!(s.branches, l.branches);
    }
}

fn user(root: &Path, std: bool, stream: bool) -> LoadOptions {
    let mut o = LoadOptions::new(library());
    o.std = std;
    o.stream = stream;
    o.user = Some(UserCrate {
        name: "app".into(),
        root: root.join("main.rs"),
        edition: 2024,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    o
}

/// A tree with the constructs discovery on tokens has to get right.
fn tricky(name: &str) -> std::path::PathBuf {
    let r = scratch(name);
    write(
        &r,
        "main.rs",
        r#"
//! inner doc
#![allow(dead_code)]
/// documented
#[cfg(unix)]
#[doc(hidden)]
pub(crate) mod a;
#[cfg(any())]
mod gone { mod below_gone; }
mod inl {
    #![cfg(unix)]
    pub mod deep;
    #[path = "elsewhere.rs"]
    mod moved;
}
mod inl_dead {
    #![cfg(windows)]
    mod never;
}
impl Foo { fn f() { const _: () = {}; } }
const C: [u8; 3] = [1, 2, 3];
unsafe extern "C" { fn ext(); }
macro_rules! m { () => { mod from_macro; } }
cfg_select! {
    unix => {
        mod sel;
        #[cfg(any())] mod sel_dead;
        cfg_if! { if #[cfg(unix)] { mod nested_if; } else { mod nested_else; } }
    }
    _ => { mod other; }
}
#[cfg(test)]
mod tests {
    fn t() { let _ = include_str!("dead.txt"); }
}
#[doc = include_str!("doc.md")]
#[cfg(doctest)]
struct ReadmeDoctests;
fn main() { let _ = include_str!("live.txt"); }
include!("inc.rs");
"#,
    );
    write(&r, "a.rs", "mod a2;\npub fn a() {}\n");
    write(&r, "a/a2.rs", "pub fn a2() {}\n");
    write(&r, "inl/deep.rs", "pub fn deep() {}\n");
    write(&r, "inl/elsewhere.rs", "pub fn moved() {}\n");
    write(&r, "sel.rs", "pub fn sel() {}\n");
    write(&r, "nested_if.rs", "pub fn n() {}\n");
    write(&r, "live.txt", "live");
    write(&r, "inc.rs", "mod from_inc;\nfn included() {}\n");
    write(&r, "from_inc.rs", "pub fn from_inc() {}\n");
    r
}

#[test]
fn user_tree_loads_the_same_both_ways() {
    crash_report();
    let root = tricky("stream_tricky");
    for std in [false, true] {
        let s = loader(4).load(user(&root, std, true)).unwrap();
        let l = loader(4).load(user(&root, std, false)).unwrap();
        assert!(s.stats.stream.is_some(), "std={std}: the streaming load fell back");
        assert_eq!(first_difference(&s, &l), None, "std={std}");
        assert_eq!(digest(&s), digest(&l), "std={std}");
        // What is read: the live files only.
        let rel: Vec<String> = s
            .files
            .iter()
            .filter(|f| f.path.starts_with(&root))
            .map(|f| f.path.strip_prefix(&root).unwrap().display().to_string())
            .collect();
        for gone in
            ["below_gone.rs", "never.rs", "sel_dead.rs", "nested_else.rs", "other.rs", "from_macro.rs", "dead.txt"]
        {
            assert!(!rel.iter().any(|r| r.ends_with(gone)), "{gone} was loaded: {rel:?}");
        }
        for live in
            ["a.rs", "a/a2.rs", "inl/deep.rs", "inl/elsewhere.rs", "sel.rs", "nested_if.rs", "inc.rs", "from_inc.rs"]
        {
            assert!(rel.iter().any(|r| r == live), "{live} not loaded: {rel:?}");
        }
        assert_eq!(s.data.len(), 1);
        assert_eq!(s.data[0].bytes, b"live");
    }
}

/// Discovery on tokens cannot see that an item nested in an impl is removed by `cfg`: the arena can, so the streaming
/// load notices and falls back to the level-by-level load, which must not read the file.
#[test]
fn nested_dead_include_falls_back() {
    crash_report();
    let r = scratch("stream_fallback");
    write(
        &r,
        "main.rs",
        "struct S;\nimpl S {\n    #[cfg(any())]\n    fn dead() { include!(\"dead.rs\"); }\n}\nfn main() {}\n",
    );
    write(&r, "dead.rs", "fn dead_included() {}\n");
    let ld = loader(4).load(user(&r, false, true)).unwrap();
    assert!(ld.stats.stream.is_none(), "must have fallen back");
    assert_eq!(ld.n_files(), 1, "the dead include was read");
    let seq = loader(4).load(user(&r, false, false)).unwrap();
    assert_eq!(digest(&ld), digest(&seq));
}

#[test]
fn delimiter_errors_are_reported_the_same_way() {
    crash_report();
    let r = scratch("stream_broken");
    write(&r, "main.rs", "mod ok;\nmod broken;\nfn main() {}\n");
    write(&r, "ok.rs", "pub fn ok() {}\n");
    write(&r, "broken.rs", "pub fn f() { }}\nmod below;\n");
    write(&r, "below.rs", "pub fn below() {}\n");
    let s = loader(4).load(user(&r, false, true)).unwrap();
    let l = loader(4).load(user(&r, false, false)).unwrap();
    assert!(!s.diags.is_empty());
    assert_eq!(digest(&s), digest(&l));
}

#[test]
fn nothing_to_load_is_an_empty_load() {
    crash_report();
    let mut o = LoadOptions::new(library());
    o.std = false;
    let s = loader(3).load(o.clone()).unwrap();
    o.stream = false;
    let l = loader(3).load(o).unwrap();
    assert_eq!((s.n_files(), s.n_tokens, s.n_nodes), (0, 0, 0));
    assert_eq!(first_difference(&s, &l), None);
}

#[test]
fn one_thread_and_many_threads_load_the_same() {
    crash_report();
    let root = tricky("stream_threads");
    let one = loader(1).load(user(&root, true, true)).unwrap();
    let many = loader(16).load(user(&root, true, true)).unwrap();
    assert!(one.stats.stream.is_some() && many.stats.stream.is_some());
    assert_eq!(digest(&one), digest(&many));
}

#[test]
fn exceeding_a_capacity_is_an_error_that_names_it() {
    crash_report();
    for (cap, what) in [
        (concorde_load::Capacity { tokens: 1 << 20, ..Default::default() }, "token capacity"),
        (concorde_load::Capacity { nodes: 100_000, ..Default::default() }, "arena capacity"),
        (concorde_load::Capacity { src_bytes: 4 << 20, ..Default::default() }, "source capacity"),
        (concorde_load::Capacity { symbols: 4096, ..Default::default() }, "symbol capacity"),
    ] {
        let mut o = std_opts(true);
        o.capacity = cap;
        let err = loader(8).load(o).err().expect("must fail");
        assert!(err.contains(what), "{what}: {err}");
    }
}

/// `n` items, each with outer attributes after the `}` of the one before (where a big file's parse is cut), and
/// names that repeat across items (each chunk's names go through its own table).
fn items(prefix: &str, n: usize) -> String {
    let mut s = String::new();
    for i in 0..n {
        s += &format!(
            "#[inline]\n#[cfg_attr(unix, doc = \"item {i}\")]\npub fn {prefix}{i}(x: u32) -> u32 {{\n    let s = \"str \
             {i}\";\n    x + {i} + s.len() as u32 + shared_{}\n}}\n",
            i % 7
        );
    }
    s
}

#[test]
fn big_files_split_into_pieces_load_the_same() {
    crash_report();
    let r = scratch("stream_split");
    write(&r, "main.rs", "mod plain;\nmod commented;\nfn main() {}\n");
    // Cut into chunks and pieces that all work.
    write(&r, "plain.rs", &format!("#![allow(dead_code)]\n{}", items("p", 400)));
    // A block comment and a raw string over line starts in the middle: some lexing cut falls inside one of them, so
    // the file is lexed in one piece (and still parsed in pieces).
    let mut comment = String::from("/* a comment over many lines,\n");
    for i in 0..600 {
        comment += &format!("fn not_code_{i}() {{ \"\n");
    }
    comment += "*/\npub const R: &str = r#\"\n";
    for i in 0..300 {
        comment += &format!("#[inline] fn not_code_either_{i}() {{}}\n");
    }
    comment += "\"#;\n";
    write(&r, "commented.rs", &format!("{}{comment}{}", items("a", 150), items("b", 150)));
    for threads in [1, 3, 8] {
        let mk = |stream: bool| {
            let mut o = user(&r, false, stream);
            o.split_bytes = 4096;
            o
        };
        let s = loader(threads).load(mk(true)).unwrap();
        let l = loader(threads).load(mk(false)).unwrap();
        assert!(s.stats.stream.is_some(), "threads={threads}: the streaming load fell back");
        assert_eq!(first_difference(&s, &l), None, "threads={threads}");
        assert_eq!(digest(&s), digest(&l), "threads={threads}");
        // Without splitting: the same load.
        let mut o = mk(true);
        o.split_bytes = 0;
        let u = loader(threads).load(o).unwrap();
        assert_eq!(first_difference(&s, &u), None, "threads={threads}, unsplit");
    }
}

#[test]
fn pooled_loader_reuses_workers_cleanly_across_loads() {
    crash_report();
    let root = tricky("stream_pool_reuse");
    let lo = loader(8);
    // 1. First load populates the worker pool; second load reuses the warm buffers.
    let first = lo.load(user(&root, true, true)).unwrap();
    let second = lo.load(user(&root, true, true)).unwrap();
    assert!(first.stats.stream.is_some() && second.stats.stream.is_some());
    assert_eq!(first_difference(&first, &second), None);
    assert_eq!(digest(&first), digest(&second));

    // 2. A smaller user-only load followed by a full std load on the same `Loader` stays bit-identical.
    let small_a = lo.load(user(&root, false, true)).unwrap();
    let small_b = lo.load(user(&root, false, false)).unwrap();
    assert!(small_a.stats.stream.is_some());
    assert_eq!(first_difference(&small_a, &small_b), None);

    // 3. A fallback (mismatch) followed by a normal streaming load on the same `Loader` stays clean.
    let fb = scratch("stream_pool_fallback");
    write(
        &fb,
        "main.rs",
        "struct S;\nimpl S {\n    #[cfg(any())]\n    fn dead() { include!(\"dead.rs\"); }\n}\nfn main() {}\n",
    );
    write(&fb, "dead.rs", "fn dead_included() {}\n");
    let fell_back = lo.load(user(&fb, false, true)).unwrap();
    assert!(fell_back.stats.stream.is_none());
    let third = lo.load(user(&root, true, true)).unwrap();
    assert!(third.stats.stream.is_some());
    assert_eq!(first_difference(&first, &third), None);
    assert_eq!(digest(&first), digest(&third));

    // 4. Concurrent loads on the same `Loader` both succeed and match bit-for-bit.
    let (c1, c2) = std::thread::scope(|s| {
        let h1 = s.spawn(|| lo.load(user(&root, false, true)).unwrap());
        let h2 = s.spawn(|| lo.load(user(&root, false, true)).unwrap());
        (h1.join().unwrap(), h2.join().unwrap())
    });
    assert_eq!(first_difference(&small_b, &c1), None);
    assert_eq!(first_difference(&small_b, &c2), None);
}
