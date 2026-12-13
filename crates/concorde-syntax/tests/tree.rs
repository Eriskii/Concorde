mod support;

use concorde_gpu::MetalContext;
use concorde_syntax::classes as c;
use concorde_syntax::shaderdefs::NONE;
use concorde_syntax::tree;
use support::{Corpus, Uploaded};

fn run(ctx: &MetalContext, corpus: &Corpus) -> tree::TokenTrees {
    let up = Uploaded::new(ctx, corpus);
    let batch = ctx.begin_batch().unwrap();
    let t = tree::encode_token_trees(ctx, &batch, &up.input()).unwrap();
    batch.commit_and_wait().unwrap();
    t
}

fn ctx() -> MetalContext {
    let mut ctx = MetalContext::empty().unwrap();
    concorde_syntax::register(&mut ctx).unwrap();
    ctx
}

#[test]
fn lexes_like_contract() {
    let corpus =
        Corpus::from_str("/// doc\npub fn f<'a>(x: &'a u8) -> Vec<u8> { 0x1fu8; r#fn; 1.5e3f32; b'a'; \"s\"suf; }");
    let t = &corpus.toks;
    use concorde_lex::TokenKind as K;
    assert_eq!(t.kind[0], K::DocComment as u8);
    assert_eq!(corpus.text(0), "/// doc");
    let lifetime = (0..corpus.n_tokens()).find(|&i| t.kind[i] == K::Lifetime as u8).unwrap();
    assert_eq!(corpus.text(lifetime), "'a");
    assert_eq!(corpus.syms[t.aux[lifetime] as usize], "a");
    let int = (0..corpus.n_tokens()).find(|&i| t.kind[i] == K::LitInt as u8).unwrap();
    assert_eq!(corpus.syms[t.aux[int] as usize], "u8");
    let raw = (0..corpus.n_tokens()).find(|&i| corpus.text(i) == "r#fn").unwrap();
    assert_eq!(t.aux[raw], concorde_lex::sym::KW_FN);
    assert_eq!(t.flags[raw] & concorde_lex::TokenFlags::RAW, concorde_lex::TokenFlags::RAW);
}

#[test]
fn classifies_glued_terminals() {
    let ctx = ctx();
    let corpus = Corpus::from_str("a::b -> c => d ..= e ... f .. g : : h x:: <T as U>::V Vec<Vec<u8>>= 1");
    let t = run(&ctx, &corpus);
    let cls = t.class.as_slice();
    let got: Vec<u8> = cls.to_vec();
    let at = |s: &str, nth: usize| (0..corpus.n_tokens()).filter(|&i| corpus.text(i) == s).nth(nth).unwrap();
    assert_eq!(got[at(":", 0)], c::COLONCOLON);
    assert_eq!(got[at(":", 1)], c::GLUE2);
    assert_eq!(got[at("-", 0)], c::ARROW);
    assert_eq!(got[at(">", 0)], c::GLUE2);
    assert_eq!(got[at("=", 0)], c::FATARROW);
    assert_eq!(got[at(".", 0)], c::DOTDOTEQ);
    assert_eq!(got[at(".", 2)], c::ELLIPSIS);
    assert_eq!(got[at(".", 5)], c::DOTDOT);
    assert_eq!(got[at(":", 2)], c::COLON, "spaced colons stay single");
    assert_eq!(got[at(":", 3)], c::COLON);
    assert_eq!(got[at(":", 4)], c::COLONCOLON);
}

#[test]
fn matches_nested_delimiters() {
    let ctx = ctx();
    let corpus = Corpus::from_str("fn f(a: [u8; 3]) { { ( ) } [ ] } struct S { x: (u8, (u8,)) }");
    let t = run(&ctx, &corpus);
    assert!(t.errors().is_empty());
    let m = t.tree_match.as_slice();
    let open_to_close: Vec<(String, String)> = (0..corpus.n_tokens())
        .filter(|&i| m[i] != NONE && m[i] as usize > i)
        .map(|i| (corpus.text(i).to_string(), corpus.text(m[i] as usize).to_string()))
        .collect();
    assert_eq!(open_to_close.len(), 9);
    assert!(
        open_to_close.iter().all(|(o, c)| matches!((o.as_str(), c.as_str()), ("(", ")") | ("[", "]") | ("{", "}")))
    );
    for i in 0..corpus.n_tokens() {
        if m[i] != NONE {
            assert_eq!(m[m[i] as usize] as usize, i);
        }
    }
}

#[test]
fn reports_unbalanced_per_file() {
    // proc-macro2 rejects unbalanced sources, so build valid files and damage their token buffers.
    let ctx = ctx();
    let sources = vec![
        ("a.rs".into(), "fn a() { }".to_string()),
        ("b.rs".into(), "fn b() { ( ) }".to_string()),
        ("c.rs".into(), "fn c() { }".to_string()),
        ("d.rs".into(), "fn d() { ( ) }".to_string()),
        ("e.rs".into(), "fn e() {}".to_string()),
    ];
    let mut corpus = Corpus::from_sources(sources);
    let file_first_tok = |c: &Corpus, f: usize| c.toks.lo.iter().position(|&l| l >= c.file_start[f]).unwrap();
    use concorde_lex::TokenKind as K;
    // d: `)` becomes `]` (mismatched kind)
    let d = file_first_tok(&corpus, 3);
    let d_close = (d..).find(|&i| corpus.toks.kind[i] == K::CloseParen as u8).unwrap();
    corpus.toks.kind[d_close] = K::CloseBracket as u8;
    // c: duplicate the final `}` (extra close)
    let last = file_first_tok(&corpus, 3) - 1;
    for v in [&mut corpus.toks.kind, &mut corpus.toks.flags] {
        let x = v[last];
        v.insert(last, x);
    }
    for v in [&mut corpus.toks.lo, &mut corpus.toks.hi, &mut corpus.toks.aux] {
        let x = v[last];
        v.insert(last, x);
    }
    // b: drop the final `}` (unclosed)
    let c0 = file_first_tok(&corpus, 2);
    let b_last = c0 - 1;
    for v in [&mut corpus.toks.kind, &mut corpus.toks.flags] {
        v.remove(b_last);
    }
    for v in [&mut corpus.toks.lo, &mut corpus.toks.hi, &mut corpus.toks.aux] {
        v.remove(b_last);
    }
    let t = run(&ctx, &corpus);
    let errs: Vec<usize> = t.errors().iter().map(|e| e.0).collect();
    assert_eq!(errs, vec![1, 2, 3], "files b, c, d reported; a and e clean: {:?}", t.errors());
}

#[test]
fn matching_survives_large_and_deep_input() {
    let ctx = ctx();
    let mut s = String::new();
    for i in 0..4000 {
        s.push_str(&format!("fn f{i}(a: (u8, [u8; 3])) {{ {} {} }}\n", "{".repeat(i % 40), "}".repeat(i % 40)));
    }
    s.push_str(&format!("const D: u8 = {}1{};", "(".repeat(3000), ")".repeat(3000)));
    let corpus = Corpus::from_str(&s);
    assert!(corpus.n_tokens() > 100_000);
    let t = run(&ctx, &corpus);
    assert!(t.errors().is_empty());
    let m = t.tree_match.as_slice();
    // CPU stack check, test helper only: every pair the GPU found must be what a plain stack finds.
    let mut stack = Vec::new();
    for i in 0..corpus.n_tokens() {
        match t_class(&t, i) {
            c::LPAREN | c::LBRACK | c::LBRACE => stack.push(i),
            c::RPAREN | c::RBRACK | c::RBRACE => {
                let o = stack.pop().unwrap();
                assert_eq!(m[o] as usize, i);
                assert_eq!(m[i] as usize, o);
            }
            _ => assert_eq!(m[i], NONE),
        }
    }
    assert!(stack.is_empty());
}

fn t_class(t: &tree::TokenTrees, i: usize) -> u8 {
    t.class.as_slice()[i]
}
