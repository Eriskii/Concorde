//! Every `macro_rules!` of core, alloc and std (all files, whatever their cfg) must compile to bytecode.
mod support;
use concorde_expand::compile::{Env, Rules, compile_macro};
use concorde_expand::program::*;
use concorde_expand::tok::*;
use concorde_lex::cpu::CpuLexer;
use std::path::PathBuf;

pub fn library_dir() -> PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

fn rs_files(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

#[test]
fn all_macro_rules_compile() {
    let lib = library_dir();
    let mut files = vec![];
    for c in ["core/src", "alloc/src", "std/src"] {
        rs_files(&lib.join(c), &mut files);
    }
    files.sort();
    let lexer = CpuLexer::new(4);
    let loaded = lexer.lex_paths(&files).unwrap();
    loaded.lex.check().unwrap();
    let lex = &loaded.lex;
    let toks = Toks::from_slices(lex.kind(), lex.flags(), lex.lo(), lex.hi(), lex.aux());
    let src = Source::new(loaded.src.bytes()[..*loaded.file_start.last().unwrap() as usize].to_vec());
    let syms = Symbols::new(lex.sym_lo().to_vec(), lex.sym_hi().to_vec());
    let n = toks.len();
    let mr = concorde_lex::sym::MACRO_RULES;
    let mut prog = Program::default();
    let (mut ok, mut bad) = (0, vec![]);
    let mut i = 0;
    while i + 3 < n {
        if toks.kind[i] == kind::IDENT
            && toks.aux[i] == mr
            && toks.kind[i + 1] == kind::PUNCT
            && toks.aux[i + 1] == b'!' as u32
            && toks.kind[i + 2] == kind::IDENT
            && kind::is_open(toks.kind[i + 3])
        {
            let close = group_end(&toks.view(), i + 3, n);
            let env = Env { toks: &toks, src: &src, syms: &syms };
            let name = String::from_utf8_lossy(syms.text(&src, toks.aux[i + 2])).to_string();
            match compile_macro(&env, &mut prog, Rules::Body { lo: i + 4, hi: close }, MK_RULES) {
                Ok(_) => ok += 1,
                Err(e) => bad.push(format!("{name}: {} (token {})", e.msg, e.tok)),
            }
            i = close;
        }
        i += 1;
    }
    println!(
        "compiled {ok}, failed {}; code {} instrs, {} arms, meta {} words",
        bad.len(),
        prog.code.len(),
        prog.arms.len(),
        prog.meta.len()
    );
    for b in &bad {
        println!("  FAIL {b}");
    }
    assert!(bad.is_empty());
}
