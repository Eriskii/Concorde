//! A program that needs something nobody has does not build, as with rustc, and the error names what is missing.
use std::fs::File;
use std::process::Command;
use std::time::{Duration, Instant};

/// How long one build may take, waiting for other processes' GPU work included.
const LIMIT: Duration = Duration::from_secs(180);

/// Builds `src` for `target`; if `run` is true and the build succeeded, executes the binary and returns its stdout.
/// (No test here may open a `MetalContext`: the process would hold the GPU lock that the compiler waits for.)
fn build_inner(name: &str, target: &str, src: &str, run: bool) -> Result<String, String> {
    let dir = std::env::temp_dir().join(format!("concorde_missing_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("p.rs"), src).unwrap();
    let mut c = Command::new(env!("CARGO_BIN_EXE_concorde"));
    c.current_dir(&dir).env("RUSTC_BOOTSTRAP", "1");
    c.args(["build", "p.rs", "--target", target, "-o", "p"]).stderr(File::create(dir.join("err")).unwrap());
    let (mut child, t) = (c.spawn().unwrap(), Instant::now());
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if t.elapsed() > LIMIT {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let bin = dir.join("p");
    let (made, err) = (bin.exists(), std::fs::read(dir.join("err")).unwrap());
    let err = String::from_utf8_lossy(&err).into_owned();
    let out = if made && run {
        let o = Command::new(&bin).output().unwrap_or_else(|e| panic!("{name}, {target}: exec failed: {e}"));
        assert!(
            o.status.success(),
            "{name}, {target}: runtime failed ({:?}): stderr={}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        );
        String::from_utf8_lossy(&o.stdout).into_owned()
    } else {
        String::new()
    };
    let _ = std::fs::remove_dir_all(&dir);
    let status = status.unwrap_or_else(|| panic!("{name}, {target}: not built after {LIMIT:?}: {err}"));
    assert_eq!(status.success(), made, "{name}, {target}: {err}");
    if made { Ok(out) } else { Err(err) }
}

fn build(name: &str, target: &str, src: &str) -> Result<(), String> {
    build_inner(name, target, src, false).map(|_| ())
}

fn build_and_run(name: &str, target: &str, src: &str) -> String {
    build_inner(name, target, src, true).unwrap_or_else(|e| panic!("{name}, {target}: build failed: {e}"))
}

fn fails(name: &str, target: &str, src: &str, parts: &[&str]) {
    let err = build(name, target, src).expect_err("it was built");
    for p in parts {
        assert!(err.contains(p), "{name}: {p:?} is not in: {err}");
    }
}

#[test]
fn missing_symbols_and_libraries_fail_the_build() {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        eprintln!("skipped: no GPU");
        return;
    }
    let weak = |sym: &str| {
        format!(
            "#![feature(linkage)]\n#![allow(internal_features)]\n\
             unsafe extern \"C\" {{ #[linkage = \"extern_weak\"] static {sym}: Option<unsafe extern \"C\" fn()>; }}\n\
             fn main() {{ println!(\"{{}}\", unsafe {{ {sym}.is_none() }}); }}\n"
        )
    };
    let strong_static =
        "unsafe extern \"C\" { static no_such_static: u32; }\nfn main() { println!(\"{}\", unsafe { no_such_static }); }\n";
    let function = "unsafe extern \"C\" { fn no_such_function(); }\nfn main() { unsafe { no_such_function() } }\n";
    for target in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
        // Weak symbols may be missing at launch and resolve to `None` (NULL) on macOS just like Linux.
        assert_eq!(build_and_run("weak_missing", target, &weak("no_such_static")).trim(), "true");
        assert_eq!(build_and_run("weak_known", target, &weak("getpid")).trim(), "false");
        // Non-weak missing statics and functions still fail the build with clear diagnostics.
        fails("strong_static", target, strong_static, &["main uses the static `_no_such_static`"]);
        fails("function", target, function, &["main calls `_no_such_function`"]);
    }
    let zlib = "#[link(name = \"z\")]\nunsafe extern \"C\" { fn zlibVersion() -> *const u8; }\n\
                fn main() { println!(\"{:?}\", unsafe { zlibVersion() }); }\n";
    for target in ["aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu"] {
        fails("library", target, zlib, &["z (libz.so or libz.a)", target, "-L"]);
        fails("function", target, function, &["undefined symbols: no_such_function"]);
        // A weak symbol may be missing.
        build("weak", target, &weak("no_such_static")).unwrap();
    }
}
