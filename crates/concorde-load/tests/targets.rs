//! Multi-target loading verification across all 7 Concorde 1.0 triples.

mod support;

use concorde_load::cfgset::CfgSet;
use concorde_load::graph::{ALLOC, COMPILER_BUILTINS, CORE, STD};
use concorde_load::toks::NONE;
use concorde_load::{LoadOptions, TargetSpec};

#[test]
fn load_std_graph_all_seven_targets() {
    let lo = support::loader(4);
    let lib = support::library();

    for &target in TargetSpec::ALL {
        let mut opts = LoadOptions::new(&lib);
        opts.target = target;
        let ld = lo.load(opts).unwrap_or_else(|e| panic!("load failed for {}: {e}", target.triple));

        assert_eq!(ld.target(), target);
        assert_eq!(ld.stats.cfg_errors, 0, "cfg errors on {}", target.triple);
        assert!(ld.diags.is_empty(), "diags on {}: {:?}", target.triple, ld.diags);
        assert!(
            ld.missing_mods.is_empty(),
            "missing_mods on {}: {:?}",
            target.triple,
            ld.missing_mods
        );

        let loaded_crates: Vec<&str> =
            ld.crates.iter().filter(|c| c.root_file != NONE).map(|c| c.name.as_str()).collect();

        if target.no_std_only {
            assert_eq!(loaded_crates, vec!["core", "alloc", "compiler_builtins"], "{}", target.triple);
            assert_eq!(ld.crates[STD as usize].root_file, NONE);
            assert!(
                ld.crates[COMPILER_BUILTINS as usize].cfgs.iter().any(|c| c == "feature=mem"),
                "compiler_builtins must enable feature=mem on {}",
                target.triple
            );
            assert!(
                ld.crates[CORE as usize].cfgs.iter().any(|c| c == "panic=abort"),
                "core must default to panic=abort on {}",
                target.triple
            );
        } else {
            assert_eq!(loaded_crates.len(), 20, "expected 20 default std crates on {}", target.triple);
            assert_ne!(ld.crates[CORE as usize].root_file, NONE);
            assert_ne!(ld.crates[ALLOC as usize].root_file, NONE);
            assert_ne!(ld.crates[STD as usize].root_file, NONE);
            assert_eq!(
                ld.crates[STD as usize].env,
                vec![("STD_ENV_ARCH".to_string(), target.arch.as_str().to_string())],
                "STD_ENV_ARCH mismatch on {}",
                target.triple
            );
        }

        let want_arch = format!("target_arch={}", target.arch.as_str());
        let want_os = format!("target_os={}", target.os.as_str());
        let want_env = format!("target_env={}", target.env.as_str());
        let want_obj = format!("target_object_format={}", target.obj.as_str());
        for expected in [&want_arch, &want_os, &want_env, &want_obj] {
            assert!(
                ld.crates[CORE as usize].cfgs.iter().any(|c| c == expected),
                "missing {expected} on {}",
                target.triple
            );
        }
    }
}

#[test]
fn user_cfg_target_panic_override() {
    let gnu = TargetSpec::AARCH64_UNKNOWN_LINUX_GNU;
    let s = CfgSet::for_user_crate_target(gnu, false, &[], &["panic=abort".into()]);
    assert!(s.contains(b"panic", Some(b"abort")));
    assert!(!s.contains(b"panic", Some(b"unwind")));
    assert!(s.contains(b"target_os", Some(b"linux")));
    assert!(s.contains(b"target_env", Some(b"gnu")));

    let bare = TargetSpec::AARCH64_UNKNOWN_NONE;
    let s2 = CfgSet::for_user_crate_target(bare, true, &[], &[]);
    assert!(s2.contains(b"panic", Some(b"abort")));
    assert!(s2.contains(b"debug_assertions", None));
    assert!(!s2.contains(b"unix", None));

    let s3 = CfgSet::for_user_crate_target(bare, false, &[], &["panic=unwind".into()]);
    assert!(s3.contains(b"panic", Some(b"unwind")));
    assert!(!s3.contains(b"panic", Some(b"abort")));
}

#[test]
fn loader_deterministic_across_multi_chip_thread_counts() {
    let lib = support::library();
    let mut baseline: Option<(usize, usize, usize, usize)> = None;
    for &threads in &[1usize, 2, 4, 8, 12, 16] {
        let lo = support::loader(threads);
        let mut opts = LoadOptions::new(&lib);
        opts.target = TargetSpec::AARCH64_UNKNOWN_NONE;
        let ld = lo.load(opts).unwrap_or_else(|e| panic!("load failed at threads={threads}: {e}"));
        assert_eq!(ld.stats.cfg_errors, 0, "threads={threads}");
        assert!(ld.diags.is_empty(), "threads={threads}: {:?}", ld.diags);
        let sig = (ld.n_files(), ld.n_tokens, ld.n_nodes, ld.syms.count());
        match baseline {
            None => baseline = Some(sig),
            Some(want) => assert_eq!(sig, want, "load nondeterminism at threads={threads}"),
        }
    }
}
