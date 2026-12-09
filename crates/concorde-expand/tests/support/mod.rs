//! Test scaffolding: lex a snippet, compile its `macro_rules!` definitions, expand its top-level invocations.
#![allow(dead_code)]

use concorde_expand::compile::{Env, Rules, compile_macro};
use concorde_expand::expand::{ExpandError, expand_rules};
use concorde_expand::matcher::{MatchCaps, MatchScratch};
use concorde_expand::print::{normalized, tokens_to_string};
use concorde_expand::program::*;
use concorde_expand::tok::*;
use concorde_lex::cpu::CpuLexer;
use std::collections::HashMap;

#[cfg(feature = "syntax")]
pub mod corpus;
#[cfg(feature = "syntax")]
pub mod walk;

pub struct Lab {
    pub toks: Toks,
    pub src: Source,
    pub syms: Symbols,
    pub prog: Program,
    pub names: HashMap<String, u32>,
    /// Top-level invocations: (macro name, args range).
    pub calls: Vec<(String, usize, usize)>,
}

pub fn lex(code: &str) -> (Toks, Source, Symbols) {
    let lexer = CpuLexer::new(1);
    let bytes = code.as_bytes().to_vec();
    let fs = [0u32, bytes.len() as u32];
    let out = lexer.lex_blocking(&bytes, &fs).unwrap();
    let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
    let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
    (toks, Source::new(bytes), syms)
}

impl Lab {
    pub fn new(code: &str) -> Lab {
        let (toks, src, syms) = lex(code);
        let mut lab = Lab { toks, src, syms, prog: Program::default(), names: HashMap::new(), calls: vec![] };
        lab.scan();
        lab
    }

    fn text(&self, i: usize) -> String {
        String::from_utf8_lossy(self.syms.text(&self.src, self.toks.aux[i])).to_string()
    }

    fn scan(&mut self) {
        let n = self.toks.len();
        let mut i = 0;
        while i < n {
            let k = self.toks.kind[i];
            if k == kind::IDENT && self.text(i) == "macro_rules" && i + 3 < n && self.toks.aux[i + 1] == b'!' as u32 {
                let name = self.text(i + 2);
                let open = i + 3;
                let close = group_end(&self.toks.view(), open, n);
                let env = Env { toks: &self.toks, src: &self.src, syms: &self.syms };
                let id = compile_macro(&env, &mut self.prog, Rules::Body { lo: open + 1, hi: close }, MK_RULES)
                    .unwrap_or_else(|e| panic!("compile {name}: {} at token {}", e.msg, e.tok));
                self.names.insert(name, id);
                i = close + 1;
                continue;
            }
            if k == kind::IDENT
                && i + 2 < n
                && self.toks.kind[i + 1] == kind::PUNCT
                && self.toks.aux[i + 1] == b'!' as u32
                && kind::is_open(self.toks.kind[i + 2])
            {
                let close = group_end(&self.toks.view(), i + 2, n);
                self.calls.push((self.text(i), i + 3, close));
                i = close + 1;
                continue;
            }
            i += 1;
        }
    }

    /// Expands every top-level invocation, in order; each result is the normalized token text.
    pub fn expand_all(&mut self) -> Vec<Result<String, ExpandError>> {
        let mut scr = MatchScratch::new(MatchCaps::default());
        let calls = self.calls.clone();
        let mut out = vec![];
        for (n, (name, lo, hi)) in calls.iter().enumerate() {
            let Some(&m) = self.names.get(name) else { panic!("unknown macro {name}") };
            let ctx_base = 1 + n as u32 * 4;
            let r = expand_rules(&self.prog, m, &mut self.toks, &self.src, (*lo, *hi), ctx_base, &mut scr)
                .map(|e| normalized(&self.toks, &self.src, &self.syms, e.lo, e.hi));
            out.push(r);
        }
        out
    }

    pub fn pretty(&self, lo: usize, hi: usize) -> String {
        tokens_to_string(&self.toks, &self.src, &self.syms, lo, hi)
    }
}

pub fn expand1(code: &str) -> String {
    let mut lab = Lab::new(code);
    let r = lab.expand_all();
    assert_eq!(r.len(), 1, "expected one invocation");
    r.into_iter().next().unwrap().unwrap_or_else(|e| panic!("expansion failed: {e:?}"))
}

/// rustc prints pattern types as `u32 is const 0..=const 5` or `i8 is ..const 0 | const 1..`, which our parser does
/// not know: cut them from ` is ` to the end of the type.
pub fn strip_pattern_types(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(" is ") {
        let after = &rest[i + 4..];
        if after.starts_with("const ") || after.starts_with("..") {
            let j = after.find([')', '>', ';', ',']).unwrap_or(after.len());
            out.push_str(&rest[..i]);
            rest = &after[j..];
        } else {
            out.push_str(&rest[..i + 4]);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}
