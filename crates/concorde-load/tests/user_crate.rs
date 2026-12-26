//! A user crate on top of the std graph (and alone): module path rules, `#[path]`, inline nesting, cfg on modules,
//! `cfg_attr(.., path = ..)`, `cfg_select!` branches and includes, all against a scratch tree.

mod support;

use concorde_load::found::mflag;
use concorde_load::{LoadOptions, Loaded, UserCrate};
use std::path::Path;
use support::{library, loader, scratch};

fn write(root: &Path, rel: &str, text: &str) {
    let p = root.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn tree(name: &str) -> std::path::PathBuf {
    let r = scratch(name);
    write(
        &r,
        "main.rs",
        r#"
mod a;
mod b;
mod c { mod d; mod e { mod f; } }
#[path = "weird/x.rs"] mod x;
#[cfg(any())] mod missing;
#[cfg(unix)] mod unix_only;
mod inner_dead;
#[cfg(not(unix))] mod other_os;
mod g { #[path = "h.rs"] mod hh; }
cfg_select! {
    windows => { mod sel_win; }
    unix => { mod sel_unix; mod sel_inline { mod deep; } }
    _ => { mod sel_other; }
}
#[cfg_attr(unix, path = "pp.rs")] mod cap;
const S: &str = include_str!("data.txt");
include!("inc.rs");
#[doc = include_str!("doc.md")]
fn documented() {}
fn main() { let _ = S; }
"#,
    );
    write(&r, "a.rs", "mod a2;\n");
    write(&r, "a/a2.rs", "pub fn a2() {}\n");
    write(&r, "b/mod.rs", "mod b2;\n");
    write(&r, "b/b2.rs", "pub fn b2() {}\n");
    write(&r, "c/d.rs", "pub fn d() {}\n");
    write(&r, "c/e/f.rs", "pub fn f() {}\n");
    write(&r, "weird/x.rs", "mod y;\n");
    write(&r, "weird/y.rs", "pub fn y() {}\n");
    write(&r, "unix_only.rs", "pub fn u() {}\n");
    write(&r, "inner_dead.rs", "#![cfg(windows)]\nmod below_dead;\npub fn nope() {}\n");
    write(&r, "below_dead.rs", "pub fn never() {}\n");
    write(&r, "g/h.rs", "pub fn h() {}\n");
    write(&r, "sel_unix.rs", "pub fn s() {}\n");
    write(&r, "sel_inline/deep.rs", "pub fn d() {}\n");
    write(&r, "pp.rs", "pub fn pp() {}\n");
    write(&r, "data.txt", "hello");
    write(&r, "doc.md", "# doc");
    write(&r, "inc.rs", "fn included() {}\n");
    r
}

fn user_opts(root: &Path, std: bool, stream: bool, edition: u16) -> LoadOptions {
    let mut o = LoadOptions::new(library());
    o.std = std;
    o.stream = stream;
    o.user = Some(UserCrate {
        name: "app".into(), root: root.join("main.rs"), edition, debug: true, features: vec![], cfgs: vec![],
    });
    o
}

fn user(root: &Path, std: bool) -> Loaded {
    loader(4).load(user_opts(root, std, true, 2024)).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn module_files_follow_rustc_rules() {
    let root = tree("user_tree");
    let ld = user(&root, false);
    let rel: Vec<String> = ld.files.iter().map(|f| f.path.strip_prefix(&root).unwrap().display().to_string()).collect();
    let mut sorted = rel.clone();
    sorted.sort();
    let expect = [
        "a.rs", "a/a2.rs", "b/b2.rs", "b/mod.rs", "c/d.rs", "c/e/f.rs", "g/h.rs", "inc.rs",
        "inner_dead.rs", "main.rs", "pp.rs", "sel_inline/deep.rs", "sel_unix.rs", "unix_only.rs",
        "weird/x.rs", "weird/y.rs",
    ];
    assert_eq!(sorted, expect);
    assert_eq!(rel[0], "main.rs");
    // Level order: the root, then its children, then theirs.
    assert!(ld.files.windows(2).all(|w| w[0].level <= w[1].level));
    assert!(ld.diags.is_empty(), "{:?}", ld.diags);
    assert_eq!(ld.stats.cfg_errors, 0);
    // Only the user crate exists: std crates have rows but nothing loaded.
    assert!(ld.crates[0].root_file == u32::MAX && ld.crates.last().unwrap().root_file == 0);
    // include_str! of data is read, documentation include is skipped.
    assert_eq!(ld.data.len(), 1);
    assert_eq!(ld.data[0].bytes, b"hello");
    assert_eq!(ld.stats.doc_includes_skipped, 1);
    // The include is a file of the root module.
    let inc = ld.files.iter().find(|f| f.path.ends_with("inc.rs")).unwrap();
    assert_eq!((inc.kind, inc.module), (concorde_load::output::FileKind::Include, 0));
}

#[test]
fn module_table_records_status_and_nesting() {
    let root = tree("user_tree2");
    let ld = user(&root, false);
    let name = |m: &concorde_load::output::ModuleRow| String::from_utf8_lossy(ld.symbol_text(m.name)).into_owned();
    let find = |n: &str| {
        ld.modules.iter().find(|m| m.name != u32::MAX && name(m) == n).unwrap_or_else(|| panic!("no module {n}"))
    };
    assert!(find("missing").flags & mflag::CFG_FALSE != 0 && find("missing").body_file == u32::MAX);
    assert!(find("other_os").flags & mflag::CFG_FALSE != 0);
    // A file with a false inner #![cfg] is read, its module is cfg-false and nothing below it is discovered.
    assert!(find("inner_dead").flags & mflag::CFG_FALSE != 0 && find("inner_dead").body_file != u32::MAX);
    assert!(ld.modules.iter().all(|m| m.name == u32::MAX || name(m) != "below_dead"));
    assert!(find("unix_only").flags & mflag::CFG_FALSE == 0 && find("unix_only").body_file != u32::MAX);
    // Branch modules have no MOD node; the unselected arms are not recorded at all.
    assert!(find("sel_unix").flags & mflag::IN_MACRO != 0 && find("sel_unix").decl_node == u32::MAX);
    assert!(ld.modules.iter().all(|m| m.name == u32::MAX || !matches!(name(m).as_str(), "sel_win" | "sel_other")));
    // Inline modules: parent chain c -> e -> f, the body of an inline module is the declaring file.
    let (c, e, f) = (find("c"), find("e"), find("f"));
    assert!(c.flags & mflag::INLINE != 0 && e.flags & mflag::INLINE != 0 && f.flags & mflag::INLINE == 0);
    let id = |m: &concorde_load::output::ModuleRow| ld.modules.iter().position(|x| std::ptr::eq(x, m)).unwrap() as u32;
    assert_eq!(e.parent, id(c));
    assert_eq!(f.parent, id(e));
    assert_eq!(c.body_file, c.decl_file);
    // A non-mod.rs module's children (a.rs -> a2) and a #[path] file's siblings (weird/x.rs -> weird/y.rs).
    assert_eq!(find("a2").parent, id(find("a")));
    assert_eq!(find("y").parent, id(find("x")));
    // Selected branches are recorded: the cfg_select! call has a non-empty selected branch.
    assert_eq!(ld.branches.len(), 1);
    assert!(ld.branches[0].tok_hi > ld.branches[0].tok_lo);
    // The stripped arms are marked dead in the token strip column, the selected one is not.
    let dead_tokens = ld.strip().iter().filter(|&&s| s & 1 != 0).count();
    assert!(dead_tokens > 5);
}

#[test]
fn user_crate_on_top_of_std() {
    let root = tree("user_tree3");
    let ld = user(&root, true);
    let u = ld.crates.last().unwrap();
    assert!(u.user && u.root_file != u32::MAX);
    assert_eq!(
        u.deps.iter().map(|d| d.0.as_str()).collect::<Vec<_>>(),
        ["alloc", "compiler_builtins", "core", "libc", "panic_unwind", "proc_macro", "std", "test"]
    );
    // user cfgs: debug assertions on, the target's cfgs present.
    assert!(u.cfgs.iter().any(|c| c == "debug_assertions") && u.cfgs.iter().any(|c| c == "target_os=macos"));
    let std_row = &ld.crates[concorde_load::graph::STD as usize];
    assert!(!std_row.cfgs.iter().any(|c| c == "debug_assertions"));
    // 1038 files of the std graph (core_arch and core_simd included), plus the 16 of the user tree.
    assert_eq!(ld.n_files(), 1038 + 16);
}

/// A `mod name;` without its file loads (an attribute macro may consume the module around it, as rustc only loads
/// the file when expansion reaches the declaration): it is recorded, and the front fails the build if the declaration
/// is still there after expansion.
#[test]
fn missing_module_file_is_recorded() {
    let r = scratch("user_missing");
    write(&r, "main.rs", "mod nope;\nfn main() {}\n");
    let ld = loader(2).load(user_opts(&r, false, true, 2024)).expect("loads");
    assert_eq!(ld.missing_mods.len(), 1);
    let (m, err) = &ld.missing_mods[0];
    assert!(err.contains("nope.rs") && err.contains("nope/mod.rs") && err.contains("main.rs"), "{err}");
    assert_ne!(ld.modules[*m as usize].decl_node, u32::MAX);
}

/// A file whose parse fails has a partial arena (sizes never written, some all ones): its parse error is reported,
/// and the cfg pass and the module walk leave its nodes alone (a `cfg` attribute after the error indexed past the
/// file table: same-file's `#[cfg(test)] mod tests { .. Box<error::Error + Send + Sync> .. }`, a CPU worker's
/// panic in every build of a crate that used walkdir). The files after it load as before; both loaders.
#[test]
fn parse_error_with_cfg_after_it() {
    for stream in [true, false] {
        let r = scratch(if stream { "user_parse_error_stream" } else { "user_parse_error_levels" });
        write(&r, "main.rs", "mod ok;\nmod bad;\n#[cfg(unix)]\nmod after;\nfn main() {}\n");
        write(&r, "ok.rs", "#[cfg(unix)]\npub fn u() {}\n");
        write(
            &r,
            "bad.rs",
            "#![allow(x)]\n#[cfg(unix)]\nfn g() {}\ntype R = ;\n#[cfg(unix)]\nfn h() {}\n",
        );
        write(&r, "after.rs", "#[cfg(windows)]\npub fn w() {}\n");
        let ld = loader(2).load(user_opts(&r, false, stream, 2018)).expect("loads");
        assert_eq!(ld.diags.len(), 1, "{:?}", ld.diags);
        let names: Vec<String> =
            ld.files.iter().map(|f| f.path.file_name().unwrap().to_string_lossy().into_owned()).collect();
        for want in ["main.rs", "ok.rs", "bad.rs", "after.rs"] {
            assert!(names.iter().any(|n| n == want), "{want} not in {names:?}");
        }
    }
}

#[test]
fn wave120_std_tier_loads_exact_subset_of_std_graph() {
    let r = scratch("user_std_tiers");
    write(&r, "main.rs", "#![no_std]\npub fn f(x: u32) -> u32 { x + 1 }\n");

    let mut o_core = user_opts(&r, true, true, 2024);
    o_core.std_tier = concorde_load::StdTier::CoreOnly;
    let ld_core = loader(2).load(o_core).expect("CoreOnly loads");
    assert!(ld_core.diags.is_empty(), "{:?}", ld_core.diags);
    let loaded_core: Vec<&str> = ld_core
        .crates
        .iter()
        .filter(|c| c.root_file != u32::MAX)
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(loaded_core, ["core", "compiler_builtins", "app"]);

    let mut o_alloc = user_opts(&r, true, true, 2024);
    o_alloc.std_tier = concorde_load::StdTier::CoreAlloc;
    let ld_alloc = loader(2).load(o_alloc).expect("CoreAlloc loads");
    assert!(ld_alloc.diags.is_empty(), "{:?}", ld_alloc.diags);
    let loaded_alloc: Vec<&str> = ld_alloc
        .crates
        .iter()
        .filter(|c| c.root_file != u32::MAX)
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(loaded_alloc, ["core", "alloc", "compiler_builtins", "app"]);
    assert!(ld_core.n_tokens < ld_alloc.n_tokens);
    assert!(ld_core.n_files() < ld_alloc.n_files());
}
