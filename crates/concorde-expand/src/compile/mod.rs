//! `macro_rules!` and `macro` definitions to bytecode (`isa`), from the tokens of the definition body.
//!
//! The input is a token range: the contents of the braces of `macro_rules! name { .. }` (rules separated by `;`),
//! the contents of the braces of a `macro name { .. }` with several rules (separated by `,` or `;`), or for the
//! single-rule form `macro name(args) { body }` the two groups. A rule is `(matcher) => {transcriber}`; the
//! delimiters of both groups are free.

mod matcher;
mod transcriber;

use crate::isa::*;
use crate::program::*;
use crate::tok::*;

pub struct Env<'a> {
    pub toks: &'a Toks,
    pub src: &'a Source,
    pub syms: &'a Symbols,
}

#[derive(Debug, Clone)]
pub struct CompileError {
    pub tok: usize,
    pub msg: String,
}

pub(crate) type R<T> = Result<T, CompileError>;

pub(crate) fn err<T>(tok: usize, msg: impl Into<String>) -> R<T> {
    Err(CompileError { tok, msg: msg.into() })
}

#[derive(Clone, Debug)]
pub(crate) struct Binding {
    pub name: u32,
    /// The syntax context of the name's token: metavariables are compared with hygiene, as rustc's
    /// `MacroRulesNormalizedIdent` (a macro made by a macro may have two `$arg`s from different expansions).
    pub ctx: u32,
    pub frag: u32,
    pub chain: Vec<u8>,
}

/// State of the arm being compiled.
pub(crate) struct Cx<'a> {
    pub env: &'a Env<'a>,
    pub bindings: Vec<Binding>,
    pub rep_parent: Vec<u8>,
    pub classes: Vec<u32>,
    /// Leave inert attributes (`doc`, `stable`, ..) out of item-level transcriber text.
    pub strip_inert: bool,
    /// A definition written before edition 2021: `pat` is `pat_param` (no top-level `|`).
    pub pat_param: bool,
}

impl Cx<'_> {
    pub fn v(&self) -> TokView<'_> {
        self.env.toks.view()
    }
    pub fn is_punct(&self, i: usize, c: u8) -> bool {
        self.env.toks.kind[i] == kind::PUNCT && self.env.toks.aux[i] == c as u32
    }
    pub fn class_of(&mut self, tok: usize) -> u32 {
        let c = self.env.toks.ctx[tok];
        match self.classes.iter().position(|&x| x == c) {
            Some(p) => p as u32,
            None => {
                self.classes.push(c);
                self.classes.len() as u32 - 1
            }
        }
    }
    pub fn frag_kind(&self, tok: usize) -> R<u32> {
        let t = self.env.toks;
        if t.kind[tok] == kind::IDENT {
            let name = self.env.syms.text(self.env.src, t.aux[tok]);
            if let Some(p) = FRAG_NAMES.iter().position(|n| n.as_bytes() == name) {
                let p = p as u32;
                return Ok(if p == FK_PAT && self.pat_param { FK_PAT_PARAM } else { p });
            }
        }
        err(tok, "invalid fragment specifier")
    }
    /// The separator and Kleene operator after a repetition group closing at `close`: (separator token, op, index
    /// after the operator).
    pub fn kleene(&self, close: usize, hi: usize) -> R<(Option<usize>, u8, usize)> {
        let t = self.env.toks;
        let op_at = |i: usize| -> Option<u8> {
            (i < hi && t.kind[i] == kind::PUNCT && matches!(t.aux[i] as u8, b'*' | b'+' | b'?')).then(|| t.aux[i] as u8)
        };
        let i = close + 1;
        if i >= hi {
            return err(close, "expected one of: `*`, `+`, or `?`");
        }
        if let Some(op) = op_at(i) {
            return Ok((None, op, i + 1));
        }
        let g = glue_len(&self.v(), i, hi);
        match op_at(i + g) {
            Some(op) => Ok((Some(i), op, i + g + 1)),
            None => err(i, "expected one of: `*`, `+`, or `?`"),
        }
    }
}

/// Compile-time flag in `kind_flags` of `compile_macro` (not stored): drop the inert attributes (`doc`, `stable`,
/// `unstable`, `rustc_const_stable`, `rustc_const_unstable`) written in the item-level text of transcribers. They
/// change nothing about the program, and make 35% of the tokens of the std expansions. The output then differs from
/// rustc's by exactly those attributes.
pub const CF_STRIP_INERT: u32 = 1 << 16;

/// Compile-time flag in `kind_flags` of `compile_macro` (not stored): the definition's tokens are of an edition before
/// 2021, where a `pat` fragment is `pat_param`, which stops at a top-level `|` (rustc reads the edition off the
/// fragment specifier's span).
pub const CF_PAT_PARAM: u32 = 1 << 17;

/// Where the rules of a definition are.
#[derive(Clone)]
pub enum Rules {
    /// `macro_rules!` or multi-rule `macro`: the tokens between the braces.
    Body { lo: usize, hi: usize },
    /// `macro name(args) { body }`: matcher contents and transcriber contents.
    Single { args: (usize, usize), body: (usize, usize) },
}

/// Compiles one definition into `prog` and returns the macro id.
pub fn compile_macro(env: &Env, prog: &mut Program, rules: Rules, kind_flags: u32) -> R<u32> {
    let strip_inert = kind_flags & CF_STRIP_INERT != 0;
    let pat_param = kind_flags & CF_PAT_PARAM != 0;
    let kind_flags = kind_flags & !(CF_STRIP_INERT | CF_PAT_PARAM);
    let mut cx = Cx { env, bindings: vec![], rep_parent: vec![], classes: vec![], strip_inert, pat_param };
    let first_arm = prog.arms.len() as u32;
    let mut spans: Vec<((usize, usize), (usize, usize))> = vec![];
    match rules {
        Rules::Single { args, body } => spans.push((args, body)),
        Rules::Body { lo, hi } => {
            let t = env.toks;
            let mut i = lo;
            while i < hi {
                if !kind::is_open(t.kind[i]) {
                    return err(i, "expected a macro matcher group");
                }
                let m_end = group_end(&cx.v(), i, hi);
                let arrow = m_end + 1;
                if arrow + 1 >= hi || !(cx.is_punct(arrow, b'=') && cx.is_punct(arrow + 1, b'>')) {
                    return err(arrow.min(hi - 1), "expected `=>` after the macro matcher");
                }
                let b = arrow + 2;
                if b >= hi || !kind::is_open(t.kind[b]) {
                    return err(b.min(hi - 1), "expected a macro transcriber group");
                }
                let b_end = group_end(&cx.v(), b, hi);
                spans.push(((i + 1, m_end), (b + 1, b_end)));
                i = b_end + 1;
                if i < hi && (cx.is_punct(i, b';') || cx.is_punct(i, b',')) {
                    i += 1;
                }
            }
        }
    }
    for (m, t) in spans {
        cx.bindings.clear();
        cx.rep_parent.clear();
        let matcher_pc = prog.code.len() as u32;
        matcher::compile(&mut cx, prog, m.0, m.1)?;
        let trans_pc = prog.code.len() as u32;
        transcriber::compile(&mut cx, prog, t.0, t.1)?;
        let meta_off = prog.meta.len() as u32;
        for b in &cx.bindings {
            let mut chain = [0xFFu32; MAX_DEPTH];
            for (k, c) in b.chain.iter().enumerate() {
                chain[k] = *c as u32;
            }
            let lo = chain[0] | chain[1] << 8 | chain[2] << 16 | chain[3] << 24;
            let hi_w = chain[4] | chain[5] << 8 | chain[6] << 16 | chain[7] << 24;
            prog.meta.push(b.frag | (b.chain.len() as u32) << 8);
            prog.meta.push(lo);
            prog.meta.push(hi_w);
            prog.meta.push(b.name);
        }
        prog.meta.extend(cx.rep_parent.iter().map(|&p| p as u32));
        let nb = cx.bindings.len() as u32;
        let nr = cx.rep_parent.len() as u32;
        if nb as usize > MAX_BINDINGS || nr as usize > MAX_REPS {
            return err(m.0, "macro has too many metavariables or repetitions for the expander");
        }
        prog.arms.push([matcher_pc, trans_pc, nb | nr << 16, meta_off]);
    }
    let class_off = prog.meta.len() as u32;
    prog.meta.push(cx.classes.len() as u32);
    prog.meta.extend(cx.classes.iter().copied());
    let id = prog.macros.len() as u32;
    prog.macros.push([first_arm, prog.arms.len() as u32 - first_arm, kind_flags, class_off]);
    Ok(id)
}
