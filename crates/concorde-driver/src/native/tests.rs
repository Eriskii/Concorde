use super::macho::image_matches;
use super::*;

fn toks(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn parses_link_framework_attrs() {
    assert_eq!(
        parse_link_framework_attrs(&toks(&["#", "[", "link", "(", "name", "=", "\"AppKit\"", ",", "kind", "=", "\"framework\"", ")", "]"])),
        vec!["AppKit"]
    );
    assert_eq!(
        parse_link_framework_attrs(&toks(&["link", "(", "kind", "=", "\"framework\"", ",", "name", "=", "\"Metal\"", ",", "modifiers", "=", "\"-bundle\"", ")"])),
        vec!["Metal"]
    );
    assert_eq!(
        parse_link_framework_attrs(&toks(&[
            "cfg_attr", "(", "target_os", "=", "\"macos\"", ",",
            "link", "(", "name", "=", "\"CoreFoundation\"", ",", "kind", "=", "\"framework\"", ")", ",",
            "link", "(", "name", "=", "\"z\"", ")", ")"
        ])),
        vec!["CoreFoundation"]
    );
    assert!(parse_link_framework_attrs(&toks(&["link", "(", "name", "=", "\"objc\"", ")"])).is_empty());
}

#[test]
fn matches_dyld_image_paths() {
    assert!(image_matches(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation",
        "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation"
    ));
    assert!(!image_matches(
        "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices",
        "/System/Library/Frameworks/ApplicationServices.framework/Versions/A/Frameworks/ATS.framework/Versions/A/Resources/libFontRegistry.dylib"
    ));
    assert!(image_matches("/usr/lib/libobjc.dylib", "/usr/lib/libobjc.A.dylib"));
    assert!(image_matches("/usr/lib/libz.dylib", "/usr/lib/libz.1.dylib"));
    assert!(!image_matches("/usr/lib/libc.dylib", "/usr/lib/libc++.1.dylib"));
}

#[cfg(target_vendor = "apple")]
#[test]
fn resolves_macos_shared_cache_frameworks_and_dylibs() {
    let libs = NativeLibs::find(
        &toks(&["objc", "z", "iconv", "resolv"]),
        &[],
        &toks(&["Metal", "CoreFoundation", "AppKit", "QuartzCore", "CoreAudio", "CoreGraphics"]),
        &[],
    )
    .expect("macos shared cache libs and frameworks");
    assert_eq!(libs.paths.len(), 10);
    for (i, sym) in [
        "_objc_msgSend", "_inflate", "_iconv_open", "_res_9_init", "_MTLCreateSystemDefaultDevice", "_CFRelease",
        "_NSApplicationMain", "_OBJC_CLASS_$_CAMetalLayer", "_AudioObjectGetPropertyData", "_CGMainDisplayID",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(libs.ordinal_of(sym), Some(i as u8 + 2), "sym={sym}");
    }
    let cocoa = NativeLibs::find(&[], &[], &toks(&["Cocoa"]), &[]).expect("Cocoa framework");
    assert_eq!(cocoa.ordinal_of("_NSApplicationMain"), Some(2));
    let sys_only = NativeLibs::find(
        &toks(&["c", "System", "m", "dl", "pthread", "util", "dispatch", "system_blocks"]),
        &toks(&["/usr/lib/system"]),
        &[],
        &[],
    )
    .expect("libSystem sub-libs skipped");
    assert!(sys_only.is_empty());
    let bevy_fws = NativeLibs::find(
        &[],
        &toks(&["/nonexistent/target/debug/deps"]),
        &toks(&["Carbon", "CoreVideo", "ApplicationServices", "AudioToolbox", "IOKit", "IOSurface"]),
        &[],
    )
    .expect("Bevy macOS frameworks");
    assert_eq!(bevy_fws.paths.len(), 6);
    assert_eq!(bevy_fws.ordinal_of("_IOServiceMatching"), Some(6));
}

#[cfg(target_vendor = "apple")]
#[test]
fn links_static_archive_to_cached_dylib() {
    let d = std::env::temp_dir().join(format!("concorde-native-static-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let (c_file, o_file, a_file) = (d.join("test_static.c"), d.join("test_static.o"), d.join("libconcorde_test_static.a"));
    std::fs::write(&c_file, "extern int rust_cb(int);\nint concorde_static_add(int a, int b) { return rust_cb(a) + b; }\n").unwrap();
    assert!(std::process::Command::new("/usr/bin/clang").args(["-arch", "arm64", "-c"]).arg(&c_file).arg("-o").arg(&o_file).status().expect("clang -c").success());
    assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&a_file).arg(&o_file).status().expect("ar rcs").success());
    let dir = d.to_string_lossy().into_owned();
    let libs = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[]).expect("static archive linked into dylib");
    assert_eq!(libs.paths.len(), 1);
    assert!(libs.paths[0].ends_with(".concorde.dylib"), "unexpected path: {}", libs.paths[0]);
    assert_eq!(libs.ordinal_of("_concorde_static_add"), Some(2));
    let libs2 = NativeLibs::find(&toks(&["concorde_test_static"]), &toks(&[&dir]), &[], &[]).expect("cached static archive dylib");
    assert_eq!(libs2.paths, libs.paths);
    assert_eq!(libs2.ordinal_of("_concorde_static_add"), Some(2));
    let (hc, ho, ha) = (d.join("hidden.c"), d.join("hidden.o"), d.join("libconcorde_hidden_static.a"));
    std::fs::write(&hc, "int concorde_hidden_fn(int x) { return x + 7; }\n").unwrap();
    assert!(std::process::Command::new("/usr/bin/clang")
        .args(["-arch", "arm64", "-fvisibility=hidden", "-c"])
        .arg(&hc)
        .arg("-o")
        .arg(&ho)
        .status()
        .expect("clang -fvisibility=hidden -c")
        .success());
    assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&ha).arg(&ho).status().expect("ar rcs").success());
    let hlibs = NativeLibs::find(&toks(&["concorde_hidden_static"]), &toks(&[&dir]), &[], &[]).expect("hidden static archive dylib");
    assert_eq!(hlibs.ordinal_of("_concorde_hidden_fn"), Some(2));
    let ordered = NativeLibs::find(&toks(&["concorde_hidden_static", "z", "c++"]), &toks(&[&dir]), &[], &[])
        .expect("shared dylibs before static archive wrapper");
    assert_eq!(ordered.paths.len(), 3);
    assert!(ordered.paths[0].contains("libz"), "got {}", ordered.paths[0]);
    assert!(ordered.paths[1].contains("libc++"), "got {}", ordered.paths[1]);
    assert!(ordered.paths[2].ends_with(".concorde.dylib"), "got {}", ordered.paths[2]);
    assert_eq!(ordered.ordinal_of("_inflate"), Some(2));
    assert_eq!(ordered.ordinal_of("_concorde_hidden_fn"), Some(4));
    let grp = d.join("sibling_group");
    std::fs::create_dir_all(&grp).unwrap();
    let (c1, o1, a1) = (grp.join("def.c"), grp.join("def.o"), grp.join("libconcorde_grp_def.a"));
    let (c2, o2, a2) = (grp.join("use.c"), grp.join("use.o"), grp.join("libconcorde_grp_use.a"));
    std::fs::write(&c1, "const int concorde_grp_tbl[4] = {10, 20, 30, 40};\n").unwrap();
    std::fs::write(&c2, "extern const int concorde_grp_tbl[4];\nint concorde_grp_read(int i) { return concorde_grp_tbl[i & 3]; }\n").unwrap();
    for (c, o, a) in [(&c1, &o1, &a1), (&c2, &o2, &a2)] {
        assert!(std::process::Command::new("/usr/bin/clang")
            .args(["-arch", "arm64", "-fvisibility=hidden", "-O2", "-c"])
            .arg(c).arg("-o").arg(o)
            .status().expect("clang -fvisibility=hidden").success());
        assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(a).arg(o).status().expect("ar rcs").success());
    }
    let grp_dir = grp.to_string_lossy().into_owned();
    let bundled = NativeLibs::find(&toks(&["concorde_grp_use", "concorde_grp_def"]), &toks(&[&grp_dir]), &[], &[])
        .expect("sibling hidden archives bundled into one dylib");
    assert_eq!(bundled.paths.len(), 1);
    assert!(bundled.paths[0].contains("_bundle.") && bundled.paths[0].ends_with(".concorde.dylib"), "got {}", bundled.paths[0]);
    assert_eq!(bundled.ordinal_of("_concorde_grp_read"), Some(2));
    assert_eq!(bundled.ordinal_of("_concorde_grp_tbl"), Some(2));
    let (pdir1, pdir2) = (d.join("parser_a"), d.join("parser_b"));
    std::fs::create_dir_all(&pdir1).unwrap();
    std::fs::create_dir_all(&pdir2).unwrap();
    for (dir_p, sym) in [(&pdir1, "concorde_parser_gleam"), (&pdir2, "concorde_parser_nix")] {
        let (cf, of, af) = (dir_p.join("p.c"), dir_p.join("p.o"), dir_p.join("libparser.a"));
        std::fs::write(&cf, format!("int {sym}(void) {{ return 1; }}\n")).unwrap();
        assert!(std::process::Command::new("/usr/bin/clang")
            .args(["-arch", "arm64", "-c"]).arg(&cf).arg("-o").arg(&of)
            .status().expect("clang -c").success());
        assert!(std::process::Command::new("/usr/bin/ar").args(["rcs"]).arg(&af).arg(&of).status().expect("ar rcs").success());
    }
    let (ps1, ps2) = (pdir1.to_string_lossy().into_owned(), pdir2.to_string_lossy().into_owned());
    let both = NativeLibs::find(&toks(&["parser"]), &toks(&[&ps1, &ps2]), &[], &[])
        .expect("both same-named libparser.a archives resolved");
    assert_eq!(both.paths.len(), 2);
    assert_eq!(both.ordinal_of("_concorde_parser_gleam"), Some(2));
    assert_eq!(both.ordinal_of("_concorde_parser_nix"), Some(3));
    let _ = std::fs::remove_dir_all(&d);
}

#[cfg(target_vendor = "apple")]
#[test]
fn resolves_x86_64_darwin_sdk_tbd_libraries_and_frameworks() {
    let sys = libsystem_tbd_exports(concorde_load::Arch::X86_64).expect("macOS SDK libSystem.B.tbd");
    assert!(sys.contains("_malloc"), "libSystem.B.tbd missing _malloc");
    assert!(sys.contains("__Unwind_Resume"), "libSystem.B.tbd missing __Unwind_Resume");
    assert!(sys.contains("_stat$INODE64"), "libSystem.B.tbd missing x86_64 _stat$INODE64");
    assert!(!sys.contains("__concorde_nonexistent_sym_xyz"));

    let libs = NativeLibs::find_for_target(
        concorde_load::TargetSpec::X86_64_APPLE_DARWIN,
        &toks(&["z", "objc", "iconv"]),
        &[],
        &toks(&["CoreFoundation", "Security"]),
        &[],
    )
    .expect("x86_64-apple-darwin SDK .tbd resolution");
    assert_eq!(libs.paths.len(), 5);
    assert_eq!(libs.paths[0], "/usr/lib/libz.1.dylib");
    assert_eq!(libs.ordinal_of("_inflate"), Some(2));
    assert_eq!(libs.ordinal_of("_objc_msgSend"), Some(3));
    assert_eq!(libs.ordinal_of("_iconv_open"), Some(4));
    assert_eq!(libs.ordinal_of("_CFRelease"), Some(5));
    assert_eq!(libs.ordinal_of("_SecRandomCopyBytes"), Some(6));
}

#[test]
fn finds_elf_static_archives_in_search_dirs() {
    let d = std::env::temp_dir().join(format!("concorde-elf-archives-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let a1 = d.join("libfoo.a");
    let a2 = d.join("libbar.a");
    std::fs::write(&a1, b"!<arch>\n").unwrap();
    std::fs::write(&a2, b"!<arch>\n").unwrap();
    let dir = d.to_string_lossy().into_owned();
    let found = find_elf_static_archives(&toks(&["c", "m", "foo", "bar", "foo", "missing"]), &toks(&[&dir]));
    assert_eq!(found, vec![a1.canonicalize().unwrap(), a2.canonicalize().unwrap()]);
    let _ = std::fs::remove_dir_all(&d);
}
