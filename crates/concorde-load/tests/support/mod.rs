//! Shared helpers of the integration tests.
#![allow(dead_code)]

use concorde_lex::cpu::CpuLexer;
use concorde_load::{LoadOptions, Loaded, Loader};
use concorde_syntax::cpu::{CpuOptions, CpuParser, Pool, Tokens};
use concorde_syntax::grammar;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// `<sysroot>/lib/rustlib/src/rust/library` of the toolchain on PATH.
pub fn library() -> PathBuf {
    static LIB: OnceLock<PathBuf> = OnceLock::new();
    LIB.get_or_init(|| {
        let out = Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()))
            .args(["--print", "sysroot"])
            .output()
            .expect("rustc on PATH");
        PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
    })
    .clone()
}

pub fn loader(threads: usize) -> Loader {
    Loader::new(threads).expect("loader")
}

pub fn load(threads: usize, f: impl FnOnce(&mut LoadOptions)) -> Loaded {
    let mut opts = LoadOptions::new(library());
    f(&mut opts);
    loader(threads).load(opts).expect("load")
}

/// Strips `..` and `.` components lexically.
pub fn normalize(p: &Path) -> PathBuf {
    concorde_load::modpath::normalize(p)
}

/// A scratch directory under the target tmp dir, private to this process (test runs of several people or agents
/// share the tree, and a run that emptied the directory under another run broke it), emptied first. Directories of
/// processes that are gone are removed.
pub fn scratch(name: &str) -> PathBuf {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let prefix = format!("{name}.");
    for e in std::fs::read_dir(&base).into_iter().flatten().flatten() {
        let file_name = e.file_name();
        let Some(pid) = file_name.to_str().and_then(|n| n.strip_prefix(&prefix)).and_then(|p| p.parse::<i32>().ok())
        else {
            continue;
        };
        // SAFETY: signal 0 only checks that the process exists.
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        if !alive {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
    let dir = base.join(format!("{prefix}{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn first_diff<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
        panic!("{name}: first difference at {i}: global {:?} vs one-shot {:?}", a[i], b[i]);
    }
}

/// Lexes and parses all of `ld`'s files in one batch and compares every column and table with `ld`'s.
pub fn assert_equals_one_shot(ld: &Loaded) {
    let paths: Vec<&std::path::Path> = ld.files.iter().map(|f| f.path.as_path()).collect();
    let lexer = CpuLexer::new(8);
    let one = lexer.lex_paths(&paths).unwrap();
    one.lex.check().unwrap();
    assert_eq!(one.src.bytes(), ld.src(), "source bytes");
    assert_eq!(one.file_start, ld.file_start, "file_start");
    let lx = &one.lex;
    first_diff("kind", ld.kind(), lx.kind());
    first_diff("flags", ld.flags(), lx.flags());
    first_diff("lo", ld.lo(), lx.lo());
    first_diff("hi", ld.hi(), lx.hi());
    first_diff("aux", ld.aux(), lx.aux());
    first_diff("sym_lo", ld.sym_lo(), lx.sym_lo());
    first_diff("sym_hi", ld.sym_hi(), lx.sym_hi());
    first_diff("file_tok", &ld.file_tok, &lx.file_token_start);

    let program = grammar::build().unwrap();
    let parser = CpuParser::new(&program).unwrap();
    let pool = Pool::new(8);
    let toks = Tokens { kind: lx.kind(), flags: lx.flags(), lo: lx.lo(), aux: lx.aux(), file_start: &one.file_start };
    let out = parser.parse(&pool, &toks, &CpuOptions::exact()).unwrap();
    assert!(out.errors.is_empty());
    first_diff("class", ld.class(), out.trees.class.as_slice());
    first_diff("tree_match", ld.tree_match(), out.trees.tree_match.as_slice());
    first_diff("file_err", &ld.file_err, out.trees.file_err.as_slice());
    assert_eq!(ld.n_nodes, out.ast.n_nodes, "node count");
    first_diff("head", ld.head(), out.ast.head.as_slice());
    first_diff("parent", ld.parent(), out.ast.parent.as_slice());
    first_diff("size", ld.size(), out.ast.size.as_slice());
    first_diff("tok_lo", ld.tok_lo(), out.ast.tok_lo.as_slice());
    first_diff("tok_hi", ld.tok_hi(), out.ast.tok_hi.as_slice());
    first_diff("payload", ld.payload(), out.ast.payload.as_slice());
    eprintln!(
        "{} files, {} tokens, {} nodes, {} symbols identical to a one-shot lex and parse",
        ld.n_files(),
        ld.n_tokens,
        ld.n_nodes,
        ld.syms.count()
    );
}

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
pub fn digest(ld: &Loaded) -> u64 {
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
        h.words(&[d.includer]);
    }
    for d in &ld.diags {
        h.words(&[d.file, d.token]);
        h.bytes(d.message.as_bytes());
    }
    for c in &ld.crates {
        h.words(&[c.root_file, c.root_module]);
    }
    h.words(&[ld.stats.cfg_errors, ld.stats.doc_includes_skipped, ld.n_tokens as u32, ld.n_nodes as u32]);
    h.words(&ld.lazy_modules());
    h.0
}

fn diff_slice<T: PartialEq + std::fmt::Debug>(name: &str, a: &[T], b: &[T]) -> Option<String> {
    if a.len() != b.len() {
        return Some(format!("{name}: {} entries against {}", a.len(), b.len()));
    }
    (0..a.len()).find(|&i| a[i] != b[i]).map(|i| format!("{name}[{i}]: {:?} against {:?}", a[i], b[i]))
}

/// The first difference between two loads, column by column and table by table (`None`: identical).
pub fn first_difference(a: &Loaded, b: &Loaded) -> Option<String> {
    let mut found = None;
    macro_rules! cmp {
        ($($name:ident),*) => {$(
            if found.is_none() { found = diff_slice(stringify!($name), a.$name(), b.$name()); }
        )*};
    }
    cmp!(
        kind, flags, class, strip, mark, lo, hi, aux, tree_match, head, parent, size, tok_lo, tok_hi, payload, sym_lo,
        sym_hi
    );
    macro_rules! cmpf {
        ($($name:ident),*) => {$(
            if found.is_none() { found = diff_slice(stringify!($name), &a.$name, &b.$name); }
        )*};
    }
    cmpf!(file_start, file_tok, file_node, file_err);
    if found.is_none() {
        let (fa, fb): (Vec<_>, Vec<_>) = (
            a.files.iter().map(|f| (f.path.clone(), f.crate_id, f.kind as u8, f.module, f.includer, f.level)).collect(),
            b.files.iter().map(|f| (f.path.clone(), f.crate_id, f.kind as u8, f.module, f.includer, f.level)).collect(),
        );
        found = diff_slice("files", &fa, &fb);
    }
    if found.is_none() {
        let row = |m: &concorde_load::output::ModuleRow| {
            (m.crate_id, m.parent, m.name, m.decl_file, m.decl_node, m.decl_tok, m.body_file, m.flags)
        };
        let (ma, mb): (Vec<_>, Vec<_>) = (a.modules.iter().map(row).collect(), b.modules.iter().map(row).collect());
        found = diff_slice("modules", &ma, &mb);
    }
    if found.is_none() {
        found = diff_slice("branches", &a.branches, &b.branches);
    }
    found
}

/// Test-only: reports a crash (SIGSEGV, SIGBUS) from inside the process, then exits. (Attaching a debugger to a test
/// is not an option here.) It prints, with raw `write` calls only (the heap may be what is broken), the faulting
/// address, the program counter and the frame-pointer chain as offsets into the executable, which `nm -n` on the
/// test binary turns into function names. Call once at the start of a test.
pub fn crash_report() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    unsafe extern "C" {
        fn _dyld_get_image_vmaddr_slide(image_index: u32) -> isize;
    }
    fn out(label: &str, v: usize) {
        let mut buf = [0u8; 64];
        let mut n = 0;
        for &b in label.as_bytes() {
            buf[n] = b;
            n += 1;
        }
        buf[n] = b'0';
        buf[n + 1] = b'x';
        n += 2;
        for shift in (0..16).rev() {
            buf[n] = b"0123456789abcdef"[(v >> (shift * 4)) & 15];
            n += 1;
        }
        buf[n] = b'\n';
        unsafe { libc::write(2, buf.as_ptr().cast(), n + 1) };
    }
    extern "C" fn handler(_sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
        unsafe {
            let slide = _dyld_get_image_vmaddr_slide(0) as usize;
            out("crash: fault address ", (*info).si_addr() as usize);
            out("crash: image slide   ", slide);
            // arm64: the saved state of the interrupted thread.
            let uc = ctx.cast::<libc::ucontext_t>();
            let ss = &(*(*uc).uc_mcontext).__ss;
            out("crash: pc            ", ss.__pc as usize - slide);
            out("crash: lr            ", ss.__lr as usize - slide);
            let mut fp = ss.__fp as usize;
            for _ in 0..12 {
                if fp == 0 || !fp.is_multiple_of(8) {
                    break;
                }
                let frame = fp as *const usize;
                out("crash: caller        ", (*frame.add(1)).wrapping_sub(slide));
                fp = *frame;
            }
            libc::_exit(139);
        }
    }
    ONCE.call_once(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler as *const () as usize;
        sa.sa_flags = libc::SA_SIGINFO;
        libc::sigemptyset(&mut sa.sa_mask);
        for sig in [libc::SIGSEGV, libc::SIGBUS] {
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    });
}
