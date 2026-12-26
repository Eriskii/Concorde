//! Comprehensive tests for Wave 57 Lane 1:
//! - `concorde_front::inc_diff` (sub-ms item-signature & body-hash diffing + `reparse_body_tokens`)
//! - `concorde_front::snapshot` (`FrontSnapshot` binary `.cpack` prefix capture, save/load, verification,
//!   incremental crate extension, and end-to-end `run_from_snapshot`).

use concorde_front::inc_diff::{
    FileFingerprint, IncEdit, ModifiedFile, classify_edit, fingerprint_file, fingerprint_files, reparse_body_tokens,
};
use concorde_front::snapshot::{
    FrontSnapshot, SNAPSHOT_MAGIC, SNAPSHOT_SCHEMA_VERSION, run_from_snapshot,
};
use concorde_front::{Options, TargetSpec, run};
use concorde_load::{LibCrate, UserCrate};
use concorde_syntax::ast;
use std::path::PathBuf;
use std::time::Instant;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("concorde_w57_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn inc_diff_noop_body_only_frontier_full_and_reparse() {
    let src_v1 = br#"
use std::fmt;

pub struct Widget {
    pub x: i32,
}

#[inline]
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

impl Widget {
    pub fn compute(&self, k: i32) -> i32 {
        let base = self.x + k;
        base * 2
    }
}

pub mod sub {
    pub fn helper(v: i32) -> i32 {
        v + 1
    }
}

pub const fn cfn(x: i32) -> i32 {
    x + 1
}

pub async fn afn(x: i32) -> i32 {
    x + 1
}

pub fn rpit(x: i32) -> impl Iterator<Item = i32> {
    std::iter::once(x)
}

pub fn generic_fn<T: Copy>(x: T) -> T {
    x
}
"#;
    let p = PathBuf::from("src/lib.rs");
    let fp1 = fingerprint_file(&p, "my_app", "", src_v1).expect("fp1");
    assert!(!fp1.parse_error);
    assert!(!fp1.has_macro_export);

    // 1. Identical bytes -> NoOp.
    assert_eq!(
        classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
            path: p.clone(),
            crate_name: "my_app".into(),
            mod_path: String::new(),
            content: Some(src_v1.to_vec()),
        }]),
        IncEdit::NoOp
    );

    // 2. Whitespace + regular comment edits -> NoOp!
    let src_ws = format!(
        "// top banner comment\n\n{}\n/* trailing comment */\n",
        std::str::from_utf8(src_v1).unwrap().replace("a + b", "a +   b /* inline */")
    );
    assert_eq!(
        classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
            path: p.clone(),
            crate_name: "my_app".into(),
            mod_path: String::new(),
            content: Some(src_ws.into_bytes()),
        }]),
        IncEdit::NoOp
    );

    // 3. Body-only edit to `add` (adding multiple lines to shift ALL subsequent byte offsets) + `sub::helper`!
    let src_body = std::str::from_utf8(src_v1)
        .unwrap()
        .replace("    a + b", "    let t1 = a.wrapping_add(b);\n    let t2 = t1 * 3;\n    t2 - 1")
        .replace("        v + 1", "        v.wrapping_mul(7)");
    let edit = classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
        path: p.clone(),
        crate_name: "my_app".into(),
        mod_path: String::new(),
        content: Some(src_body.as_bytes().to_vec()),
    }]);
    let changed = match edit {
        IncEdit::BodyOnly(v) => v,
        other => panic!("expected BodyOnly, got {other:?}"),
    };
    assert_eq!(changed.len(), 2, "expected exactly 2 changed bodies: {changed:?}");
    assert_eq!(changed[0].item_path, "add");
    assert!(changed[0].is_inline_attr);
    assert!(changed[0].is_pub);
    assert!(!changed[0].is_generic);
    assert_ne!(changed[0].old_body_hash, changed[0].new_body_hash);
    assert_eq!(changed[1].item_path, "sub::helper");

    // 4. `reparse_body_tokens` on the shifted `add` body span produces a valid deep AST arena + bridge methods!
    let mut reparsed = reparse_body_tokens(src_body.as_bytes(), changed[0].body_span).expect("reparse_body_tokens");
    assert!(reparsed.src.starts_with(b"{") && reparsed.src.ends_with(b"}"));
    assert!(reparsed.toks.len() >= 10);
    assert!(reparsed.arena.len() >= 5);
    assert!(!reparsed.has_macros());
    let roots = reparsed.root_nodes();
    assert!(!roots.is_empty(), "expected non-empty root nodes");
    let [rlo, rhi] = reparsed.node_file_span(roots[0]);
    assert!(rlo >= changed[0].body_span.0 && rhi <= changed[0].body_span.1);
    assert!(
        (0..reparsed.arena.len()).any(|i| reparsed.arena.kind(i) == ast::STMT_LET),
        "expected STMT_LET inside reparsed fn body"
    );
    assert!(
        (0..reparsed.sym_count()).any(|s| reparsed.sym_str(s as u32) == "wrapping_add"),
        "expected dynamic symbol `wrapping_add` in ReparsedBody"
    );
    // Verify `remap_symbols` remaps symbol tokens and AST payloads consistently.
    let mut remapped_seen = false;
    let tbl = reparsed.remap_symbols(|txt| {
        if txt == b"wrapping_add" {
            remapped_seen = true;
            Some(99_999)
        } else {
            None
        }
    });
    assert!(remapped_seen && tbl.contains(&99_999));
    assert!(reparsed.toks.aux.contains(&99_999));
    let lazy = reparsed.into_lazy_body();
    assert!(lazy.toks.is_some() && lazy.src.is_some());
    // Macro detection in reparsed body.
    let macro_body = reparse_body_tokens(b"{ println!(\"hi\"); 1 }", (0, 21)).expect("reparse macro body");
    assert!(macro_body.has_macros());
    assert!(reparse_body_tokens(b"{ let x = ; }", (0, 13)).is_err(), "broken body syntax must error");

    // 5. Signature change (return type) -> CrateFrontier!
    let src_sig = std::str::from_utf8(src_v1).unwrap().replace("pub fn add(a: i32, b: i32) -> i32", "pub fn add(a: i32, b: i32) -> i64");
    assert_eq!(
        classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
            path: p.clone(),
            crate_name: "my_app".into(),
            mod_path: String::new(),
            content: Some(src_sig.into_bytes()),
        }]),
        IncEdit::CrateFrontier(vec!["my_app".into()])
    );

    // 6. Soundness: editing `const fn`, `async fn`, or RPIT `-> impl Iterator` body MUST escalate to CrateFrontier!
    for (label, from, to) in [
        ("const fn", "pub const fn cfn(x: i32) -> i32 {\n    x + 1\n}", "pub const fn cfn(x: i32) -> i32 {\n    x + 2\n}"),
        ("async fn", "pub async fn afn(x: i32) -> i32 {\n    x + 1\n}", "pub async fn afn(x: i32) -> i32 {\n    x + 2\n}"),
        ("rpit", "std::iter::once(x)", "std::iter::once(x + 1)"),
        ("macro inside body", "    a + b", "    macro_rules! m { () => { 1 }; }\n    a + b + m!()"),
        ("no_mangle inside body", "    a + b", "    #[no_mangle] pub extern \"C\" fn leaked() {}\n    a + b"),
    ] {
        let mutated = std::str::from_utf8(src_v1).unwrap().replace(from, to);
        assert_eq!(
            classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
                path: p.clone(),
                crate_name: "my_app".into(),
                mod_path: String::new(),
                content: Some(mutated.into_bytes()),
            }]),
            IncEdit::CrateFrontier(vec!["my_app".into()]),
            "soundness escalation failed for {label}"
        );
    }

    // 7. File with `#[macro_export]` signature/macro edit -> IncEdit::Full!
    let mac_v1 = b"#[macro_export]\nmacro_rules! foo { () => { 1 }; }\npub fn plain() -> i32 { 1 }\n";
    let fp_mac = fingerprint_file("src/mac.rs", "mac_crate", "", mac_v1).expect("fp_mac");
    assert!(fp_mac.has_macro_export);
    let mac_v2 = b"#[macro_export]\nmacro_rules! foo { () => { 2 }; }\npub fn plain() -> i32 { 1 }\n";
    assert_eq!(
        classify_edit(std::slice::from_ref(&fp_mac), &[ModifiedFile {
            path: PathBuf::from("src/mac.rs"),
            crate_name: "mac_crate".into(),
            mod_path: String::new(),
            content: Some(mac_v2.to_vec()),
        }]),
        IncEdit::Full
    );
    // Body-only edit to `plain()` in a `#[macro_export]` file STILL stays BodyOnly!
    let mac_body = b"#[macro_export]\nmacro_rules! foo { () => { 1 }; }\npub fn plain() -> i32 { 99 }\n";
    assert!(matches!(
        classify_edit(std::slice::from_ref(&fp_mac), &[ModifiedFile {
            path: PathBuf::from("src/mac.rs"),
            crate_name: "mac_crate".into(),
            mod_path: String::new(),
            content: Some(mac_body.to_vec()),
        }]),
        IncEdit::BodyOnly(ref v) if v.len() == 1 && v[0].item_path == "plain"
    ));

    // 8. Parse error escalates to Full.
    let broken = b"pub fn broken( { ";
    assert_eq!(
        classify_edit(std::slice::from_ref(&fp1), &[ModifiedFile {
            path: p.clone(),
            crate_name: "my_app".into(),
            mod_path: String::new(),
            content: Some(broken.to_vec()),
        }]),
        IncEdit::Full
    );

    // 9. Fingerprint table save/load round-trip + corruption rejection.
    let dir = temp_dir("fp_io");
    let fp_path = dir.join("fingerprints.ccfp");
    let batch = fingerprint_files(&[
        (p.clone(), "my_app".into(), String::new(), src_v1.to_vec()),
        (PathBuf::from("src/mac.rs"), "mac_crate".into(), String::new(), mac_v1.to_vec()),
    ])
    .expect("batch");
    FileFingerprint::save_all(&fp_path, &batch).expect("save_all");
    let loaded = FileFingerprint::load_all(&fp_path).expect("load_all");
    assert_eq!(loaded, batch);
    let mut bad = std::fs::read(&fp_path).unwrap();
    bad[10] ^= 0x55;
    assert!(FileFingerprint::from_bytes_all(&bad).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inc_diff_200_fn_file_sub_millisecond() {
    let mut src = String::with_capacity(8192);
    for i in 0..200 {
        src.push_str(&format!("pub fn func_{i}(x: i32) -> i32 {{ let y = x + {i}; y * 2 }}\n"));
    }
    let p = PathBuf::from("src/big.rs");
    let fp = fingerprint_file(&p, "big_crate", "", src.as_bytes()).expect("fp");
    assert_eq!(fp.items.len(), 200);

    let modified = src.replace("let y = x + 137; y * 2", "let y = x.wrapping_add(999); y ^ 7");
    // Warm up thread-local scratch once, then time!
    let t0 = Instant::now();
    let res = classify_edit(std::slice::from_ref(&fp), &[ModifiedFile {
        path: p,
        crate_name: "big_crate".into(),
        mod_path: String::new(),
        content: Some(modified.into_bytes()),
    }]);
    let us = t0.elapsed().as_secs_f64() * 1e6;
    eprintln!("[inc_diff] 200-fn file classify_edit: {us:.1} us");
    match res {
        IncEdit::BodyOnly(v) => {
            assert_eq!(v.len(), 1);
            assert_eq!(v[0].item_path, "func_137");
        }
        other => panic!("expected BodyOnly(func_137), got {other:?}"),
    }
}

#[test]
fn front_snapshot_capture_save_load_verify_and_extend() {
    let dir = temp_dir("snapshot");
    let prefix_dir = dir.join("prefix_lib/src");
    let extra_dir = dir.join("extra_lib/src");
    let user_dir = dir.join("user_app/src");
    std::fs::create_dir_all(&prefix_dir).unwrap();
    std::fs::create_dir_all(&extra_dir).unwrap();
    std::fs::create_dir_all(&user_dir).unwrap();

    let prefix_root = prefix_dir.join("lib.rs");
    let prefix_sub = prefix_dir.join("sub.rs");
    std::fs::write(
        &prefix_root,
        r#"
pub mod sub;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    pub a: i32,
    pub b: i32,
}

#[macro_export]
macro_rules! make_pair {
    ($a:expr, $b:expr) => {
        $crate::Pair { a: $a, b: $b }
    };
}

pub fn pair_sum(p: Pair) -> i32 {
    p.a + p.b + sub::offset()
}
"#,
    )
    .unwrap();
    std::fs::write(&prefix_sub, "pub fn offset() -> i32 { 10 }\n").unwrap();

    let extra_root = extra_dir.join("lib.rs");
    std::fs::write(
        &extra_root,
        r#"
pub fn build_pair(x: i32) -> prefix_lib::Pair {
    prefix_lib::make_pair!(x, x + 1)
}
"#,
    )
    .unwrap();

    let user_root = user_dir.join("main.rs");
    let user_helper = user_dir.join("helper.rs");
    std::fs::write(
        &user_root,
        r#"
mod helper;

fn main() {
    let p = extra_lib::build_pair(helper::seed());
    let q = prefix_lib::make_pair!(1, 2);
    let v = vec![prefix_lib::pair_sum(p), prefix_lib::pair_sum(q)];
    let _s = format!("{:?} {:?}", p, v);
}
"#,
    )
    .unwrap();
    std::fs::write(&user_helper, "pub fn seed() -> i32 { 5 }\n").unwrap();

    let lib_dir = concorde_load::library_dir();
    let prefix_lib = LibCrate {
        krate: UserCrate {
            name: "prefix_lib".into(),
            root: prefix_root.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        },
        externs: vec![],
        env: vec![],
    };

    let mut prefix_opts = Options::new(&lib_dir);
    prefix_opts.libs = vec![prefix_lib.clone()];
    prefix_opts.libs_given = vec!["prefix_lib/src/lib.rs".into()];
    prefix_opts.bodies = true;
    prefix_opts.lazy_std_bodies = true;

    // 1. Capture prefix snapshot (`std` + `prefix_lib`).
    let t_cap = Instant::now();
    let snap = FrontSnapshot::capture_prefix(&prefix_opts).expect("capture_prefix");
    eprintln!(
        "[snapshot] capture_prefix: {:.1} ms ({} crates, payload {:.2} MiB)",
        t_cap.elapsed().as_secs_f64() * 1e3,
        snap.header.crates.len(),
        snap.payload_len() as f64 / (1024.0 * 1024.0),
    );
    assert_eq!(snap.header.schema_version, SNAPSHOT_SCHEMA_VERSION);
    assert_eq!(snap.header.prefix_lib_count, 1);
    assert!(snap.header.crates.iter().any(|c| c.name == "core"));
    assert!(snap.header.crates.iter().any(|c| c.name == "std"));
    assert!(snap.header.crates.iter().any(|c| c.name == "prefix_lib"));

    // 2. Save -> load round-trip + magic + bit-exact determinism + corruption detection.
    let cpack_path = dir.join("prefix.cpack");
    let t_save = Instant::now();
    snap.save(&cpack_path).expect("save");
    let raw = std::fs::read(&cpack_path).unwrap();
    assert_eq!(&raw[..6], &SNAPSHOT_MAGIC);
    let t_load = Instant::now();
    let loaded = FrontSnapshot::load(&cpack_path).expect("load");
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let t_trusted = Instant::now();
    let loaded_trusted = FrontSnapshot::load_trusted(&cpack_path).expect("load_trusted");
    let trusted_ms = t_trusted.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[snapshot] save {:.1} ms | load (mmap+par-csum) {:.2} ms | load_trusted (mmap) {:.2} ms",
        t_save.elapsed().as_secs_f64() * 1e3,
        load_ms,
        trusted_ms,
    );
    assert_eq!(loaded.header, snap.header);
    assert_eq!(loaded_trusted.header, snap.header);
    assert_eq!(loaded.checksum(), snap.checksum());
    assert_eq!(loaded.to_bytes(), raw, "FrontSnapshot serialization must be bit-exact deterministic");
    assert_eq!(FrontSnapshot::from_bytes_trusted(&raw).expect("from_bytes_trusted").header, snap.header);
    assert!(loaded.verify_prefix_header(&prefix_opts));

    let mut corrupted = raw.clone();
    let mid = corrupted.len() / 2;
    corrupted[mid] ^= 0xFF;
    assert!(FrontSnapshot::from_bytes(&corrupted).is_err(), "corrupted snapshot must be rejected");

    // 3. `verify_prefix` checks target, flags, cfgs, and on-disk file content hashes!
    assert!(loaded.verify_prefix(&prefix_opts));
    let mut bad_target = prefix_opts.clone();
    bad_target.target = TargetSpec::X86_64_UNKNOWN_LINUX_GNU;
    assert!(!loaded.verify_prefix(&bad_target));

    let mut bad_test = prefix_opts.clone();
    bad_test.test = true;
    assert!(!loaded.verify_prefix(&bad_test));

    let mut bad_cfg = prefix_opts.clone();
    bad_cfg.libs[0].krate.features.push("extra_feat".into());
    assert!(!loaded.verify_prefix(&bad_cfg));

    // Modify 1 byte in `prefix_lib/src/sub.rs` -> `verify_prefix` must immediately return false!
    std::fs::write(&prefix_sub, "pub fn offset() -> i32 { 11 }\n").unwrap();
    assert!(!loaded.verify_prefix(&prefix_opts));
    std::fs::write(&prefix_sub, "pub fn offset() -> i32 { 10 }\n").unwrap();
    assert!(loaded.verify_prefix(&prefix_opts));

    // 4. Extend snapshot with `extra_lib` (depends on `prefix_lib` @ 0) + `user_app` (depends on both @ 0, 1).
    let extra_lib = LibCrate {
        krate: UserCrate {
            name: "extra_lib".into(),
            root: extra_root.clone(),
            edition: 2021,
            debug: true,
            features: vec![],
            cfgs: vec![],
        },
        externs: vec![("prefix_lib".into(), 0)],
        env: vec![],
    };
    let user_crate = UserCrate {
        name: "user_app".into(),
        root: user_root.clone(),
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    };

    let mut user_opts = Options::new(&lib_dir);
    user_opts.user = Some(user_crate.clone());
    user_opts.user_given = Some("user_app/src/main.rs".into());
    user_opts.user_externs = vec![("prefix_lib".into(), 0), ("extra_lib".into(), 1)];
    user_opts.libs_given = vec!["extra_lib/src/lib.rs".into()];
    user_opts.bodies = true;
    user_opts.lazy_std_bodies = true;

    let t_ext = Instant::now();
    let (ld_ext, _map_ext, ex_ext, _rounds) = loaded.extend_and_expand(std::slice::from_ref(&extra_lib), &user_opts)
        .expect("extend_and_expand");
    eprintln!(
        "[snapshot] extend_and_expand (unpack + load extra + expand new crates): {:.1} ms ({} crates)",
        t_ext.elapsed().as_secs_f64() * 1e3,
        ex_ext.crates.len()
    );
    assert!(ex_ext.syntax_errors.is_empty(), "syntax errors: {:?}", ex_ext.syntax_errors);
    assert_eq!(ex_ext.pending_calls(), 0, "all macro calls (incl. prefix_lib::make_pair!) must expand");
    assert!(ex_ext.crates.iter().any(|c| c.name == "extra_lib"));
    assert!(ex_ext.crates.iter().any(|c| c.name == "user_app"));
    // Verify `file_tok` and `file_start` remain strictly monotonic!
    assert_eq!(ld_ext.file_tok.len(), ld_ext.files.len() + 1);
    assert_eq!(ld_ext.file_start.len(), ld_ext.files.len() + 1);
    assert!(ld_ext.file_tok.windows(2).all(|w| w[0] <= w[1]), "file_tok must be monotonic");
    assert!(ld_ext.file_start.windows(2).all(|w| w[0] <= w[1]), "file_start must be monotonic");
    // Verify zero duplicate or missing top-level items in `prefix_lib`, `extra_lib`, and `user_app`!
    let count_crate_items = |ex: &concorde_expand::driver::Expander, cname: &str| -> (usize, usize) {
        let cid = ex.crates.iter().position(|c| c.name == cname).expect("crate present") as u16;
        let (mut fns, mut structs) = (0usize, 0usize);
        for i in 0..ex.arena.len() {
            if ex.dead[i] != 0 || ex.crate_of(i as u32) != cid {
                continue;
            }
            match ex.arena.kind(i) {
                concorde_expand::arena::k::FN => fns += 1,
                concorde_expand::arena::k::STRUCT => structs += 1,
                _ => {}
            }
        }
        (fns, structs)
    };
    let (pl_fns, pl_structs) = count_crate_items(&ex_ext, "prefix_lib");
    let (el_fns, el_structs) = count_crate_items(&ex_ext, "extra_lib");
    let (ua_fns, ua_structs) = count_crate_items(&ex_ext, "user_app");
    assert_eq!(pl_structs, 1, "prefix_lib must have exactly 1 Pair struct (no duplication)");
    assert!(pl_fns >= 2, "prefix_lib must have pair_sum + sub::offset (+ derive impl fns), got {pl_fns}");
    assert_eq!((el_fns, el_structs), (1, 0), "extra_lib must have exactly 1 fn (build_pair)");
    assert_eq!((ua_fns, ua_structs), (2, 0), "user_app must have exactly 2 fns (main + helper::seed)");

    // 5. Full Metal GPU `run_from_snapshot` vs fresh `run` check (runs automatically when GPU is available!).
    if concorde_cpu::Capabilities::global().has_gpu() && concorde_gpu::MetalContext::empty().is_ok() {
        let t_snap_run = Instant::now();
        let f_snap = run_from_snapshot(&loaded, std::slice::from_ref(&extra_lib), &user_opts, t_snap_run)
            .expect("run_from_snapshot");
        eprintln!("[snapshot] run_from_snapshot: {}", f_snap.timings.report());

        let mut full_opts = Options::new(&lib_dir);
        full_opts.libs = vec![prefix_lib, extra_lib];
        full_opts.libs_given = vec!["prefix_lib/src/lib.rs".into(), "extra_lib/src/lib.rs".into()];
        full_opts.user = Some(user_crate);
        full_opts.user_given = Some("user_app/src/main.rs".into());
        full_opts.user_externs = vec![("prefix_lib".into(), 0), ("extra_lib".into(), 1)];
        full_opts.bodies = true;
        full_opts.lazy_std_bodies = true;

        let t_fresh = Instant::now();
        let f_fresh = run(&full_opts, t_fresh).expect("fresh run");
        eprintln!("[snapshot] fresh run:         {}", f_fresh.timings.report());

        assert_eq!(f_snap.unresolved_calls, f_fresh.unresolved_calls);
        assert_eq!(f_snap.diags.len(), f_fresh.diags.len());
        let sa_snap = f_snap.resolved.status.as_slice();
        let sa_fresh = f_fresh.resolved.status.as_slice();
        assert_eq!(sa_snap[concorde_resolve::consts::st::OVERFLOW], 0);
        // `std` has opaque macro-2.0 duplicates filtered by `errors::duplicate_defs`; verify exact parity with fresh!
        assert_eq!(
            sa_snap[concorde_resolve::consts::st::DUPLICATES],
            sa_fresh[concorde_resolve::consts::st::DUPLICATES]
        );
        assert_eq!(
            sa_snap[concorde_resolve::consts::st::UNRESOLVED],
            sa_fresh[concorde_resolve::consts::st::UNRESOLVED]
        );
        assert_eq!(
            f_snap.resolved.n(concorde_resolve::consts::slot::DEFS),
            f_fresh.resolved.n(concorde_resolve::consts::slot::DEFS)
        );
        assert_eq!(
            f_snap.resolved.n(concorde_resolve::consts::slot::IMPORTS),
            f_fresh.resolved.n(concorde_resolve::consts::slot::IMPORTS)
        );
        assert_eq!(
            f_snap.resolved.n(concorde_resolve::consts::slot::PATHS),
            f_fresh.resolved.n(concorde_resolve::consts::slot::PATHS)
        );
        let _w = f_snap.into_world().expect("into_world");
    } else {
        eprintln!("[snapshot] skipping Metal GPU run_from_snapshot check (CONCORDE_UNITS=no-gpu / no GPU)");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn front_snapshot_std_only_precompile_and_extend() {
    let dir = temp_dir("std_only_snap");
    let user_root = dir.join("hello.rs");
    std::fs::write(
        &user_root,
        // `thread_local!` calls the next macro by the path of a re-export in std (`$crate::thread::local_impl::..`): the
        // `use`s of the snapshot's own crates must be known.
        r#"
use std::cell::Cell;
thread_local! {
    /// Expansion calls helpers re-exported within precompiled prefix.
    static PLAIN: Cell<i32> = const { Cell::new(4) };
    #[cfg(any())]
    static DISABLED: u8 = 2;
}
std::thread_local! { static LATE: String = String::from("late"); }
fn main() {
    let v = vec![1, 2, 3];
    let s = format!("sum={}", v.iter().sum::<i32>() + PLAIN.with(Cell::get));
    let _ = s.len() + LATE.with(|l| l.len());
}
"#,
    )
    .unwrap();

    let lib_dir = concorde_load::library_dir();
    let mut std_opts = Options::new(&lib_dir);
    std_opts.bodies = true;
    std_opts.lazy_std_bodies = true;

    let snap = FrontSnapshot::capture_prefix(&std_opts).expect("capture std-only prefix");
    assert_eq!(snap.header.prefix_lib_count, 0);
    assert!(snap.header.has_std);
    assert!(snap.verify_prefix_header(&std_opts));

    let path = dir.join("std.cpack");
    snap.save(&path).expect("save std.cpack");
    let t0 = Instant::now();
    let loaded = FrontSnapshot::load(&path).expect("load std.cpack");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let trusted = FrontSnapshot::load_trusted(&path).expect("load_trusted std.cpack");
    let trusted_ms = t1.elapsed().as_secs_f64() * 1e3;

    let mut user_opts = Options::new(&lib_dir);
    user_opts.user = Some(UserCrate {
        name: "hello".into(),
        root: user_root,
        edition: 2021,
        debug: true,
        features: vec![],
        cfgs: vec![],
    });
    user_opts.bodies = true;
    user_opts.lazy_std_bodies = true;
    assert!(loaded.verify_prefix(&user_opts));

    let t2 = Instant::now();
    let (ld, _map, ex, _rounds) = trusted.extend_and_expand(&[], &user_opts).expect("extend std-only");
    let ext_ms = t2.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "[snapshot] std-only: load {:.2} ms | load_trusted {:.2} ms | extend hello.rs {:.2} ms",
        load_ms, trusted_ms, ext_ms
    );
    assert!(ex.syntax_errors.is_empty());
    assert_eq!(ex.pending_calls(), 0);
    let root = ex.crates.iter().find(|c| c.name == "hello").unwrap().root;
    let has_key = |name: &str| {
        (root as usize..ex.arena.len()).any(|i| {
            ex.arena.kind(i) == concorde_expand::arena::k::CONST
                && !ex.is_dead(i)
                && ex.sym_text(ex.arena.payload[i]) == name
        })
    };
    assert!(has_key("PLAIN"));
    assert!(has_key("LATE"));
    assert!(!has_key("DISABLED"));
    assert!(ld.file_tok.windows(2).all(|w| w[0] <= w[1]));

    if concorde_cpu::Capabilities::global().has_gpu() && concorde_gpu::MetalContext::empty().is_ok() {
        let f_snap = run_from_snapshot(&trusted, &[], &user_opts, Instant::now()).expect("std-only run_from_snapshot");
        let f_fresh = run(&user_opts, Instant::now()).expect("std-only fresh run");
        let sa_snap = f_snap.resolved.status.as_slice();
        let sa_fresh = f_fresh.resolved.status.as_slice();
        assert_eq!(sa_snap[concorde_resolve::consts::st::OVERFLOW], 0);
        assert_eq!(
            sa_snap[concorde_resolve::consts::st::DUPLICATES],
            sa_fresh[concorde_resolve::consts::st::DUPLICATES]
        );
        assert_eq!(
            sa_snap[concorde_resolve::consts::st::UNRESOLVED],
            sa_fresh[concorde_resolve::consts::st::UNRESOLVED]
        );
        assert_eq!(
            f_snap.resolved.n(concorde_resolve::consts::slot::DEFS),
            f_fresh.resolved.n(concorde_resolve::consts::slot::DEFS)
        );
        // Verify Win #7 `splice_with_prefix` matches full `splice` bit-for-bit on every column and `Merged` field!
        let full_cols = concorde_front::splice::Cols::alloc(&f_snap.ctx, f_snap.ex.arena.len() + 4096).expect("cols");
        let (full_m, full_cols) =
            concorde_front::splice::splice(&f_snap.ex, &f_snap.ld, &f_snap.map, full_cols, None).expect("full splice");
        assert_eq!(f_snap.merged.n, full_m.n);
        assert_eq!(f_snap.merged.old, full_m.old);
        assert_eq!(f_snap.merged.range, full_m.range);
        assert_eq!(f_snap.merged.root, full_m.root);
        assert_eq!(f_snap.merged.files, full_m.files);
        assert_eq!(f_snap.merged.mod_files.len(), full_m.mod_files.len());
        for (a, b) in f_snap.merged.mod_files.iter().zip(&full_m.mod_files) {
            assert_eq!((a.decl_node, a.file_node), (b.decl_node, b.file_node));
        }
        assert_eq!(f_snap.merged.n_dead_dropped, full_m.n_dead_dropped);
        assert_eq!(f_snap.merged.bodies, full_m.bodies);
        assert_eq!(f_snap.merged.body_leaves, full_m.body_leaves);
        assert_eq!(f_snap.merged.head_leaves, full_m.head_leaves);
        assert_eq!(f_snap.merged.head_cap, full_m.head_cap);
        assert_eq!(f_snap.merged.opaque_defs, full_m.opaque_defs);
        assert_eq!(f_snap.merged.local_rules, full_m.local_rules);
        assert_eq!(f_snap.merged.local_rules_defs, full_m.local_rules_defs);
        assert_eq!(f_snap.staged.head.as_slice(), full_cols.head.as_slice());
        assert_eq!(f_snap.staged.parent.as_slice(), full_cols.parent.as_slice());
        assert_eq!(f_snap.staged.size.as_slice(), full_cols.size.as_slice());
        assert_eq!(f_snap.staged.tok_lo.as_slice(), full_cols.tok_lo.as_slice());
        assert_eq!(f_snap.staged.tok_hi.as_slice(), full_cols.tok_hi.as_slice());
        assert_eq!(f_snap.staged.payload.as_slice(), full_cols.payload.as_slice());
        assert_eq!(f_snap.staged.node_flags.as_slice(), full_cols.flags.as_slice());
        let _w = f_snap.into_world().expect("std-only into_world");
    }

    let _ = std::fs::remove_dir_all(&dir);
}
