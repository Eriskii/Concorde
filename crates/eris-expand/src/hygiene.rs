//! Syntax contexts (hygiene).
//!
//! A context is a chain of marks, one per macro expansion a token went through. Context 0 is the root. When an
//! expansion transcribes a token of its macro's definition, the token's context `c` becomes the new context
//! `(parent c, expansion e, transparency)`; tokens substituted from the invocation keep theirs. Because a
//! definition's tokens fall into few context classes (almost always one), an expansion allocates one context per
//! class, `ctx_base + class`, and the transcriber needs no table lookup: ids are deterministic and assigned by a
//! scan over expansions.
//!
//! `macro_rules!` marks are semi-transparent (local variables, labels and `$crate` are hygienic, items and fields
//! are not); `macro` 2.0 marks are opaque (everything is). The name resolver decides what that means for a path.

pub const TRANSP_SEMI: u32 = 1;
pub const TRANSP_OPAQUE: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtxData {
    pub parent: u32,
    pub expn: u32,
    pub transp: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpnData {
    pub macro_id: u32,
    /// First token of the invocation (the macro path), and the context of the invocation.
    pub call_tok: u32,
    pub call_ctx: u32,
}

#[derive(Clone)]
pub struct Hygiene {
    pub ctx: Vec<CtxData>,
    pub expn: Vec<ExpnData>,
}

impl Default for Hygiene {
    fn default() -> Self {
        Hygiene { ctx: vec![CtxData { parent: 0, expn: u32::MAX, transp: 0 }], expn: vec![] }
    }
}

impl Hygiene {
    /// Records an expansion of macro `macro_id` and allocates one context per def-token class (`classes` are the
    /// definition's own contexts). Returns `(expansion id, ctx_base)`.
    pub fn begin(&mut self, macro_id: u32, transp: u32, classes: &[u32], call_tok: u32, call_ctx: u32) -> (u32, u32) {
        let e = self.expn.len() as u32;
        self.expn.push(ExpnData { macro_id, call_tok, call_ctx });
        let base = self.ctx.len() as u32;
        for &c in classes {
            self.ctx.push(CtxData { parent: c, expn: e, transp });
        }
        (e, base)
    }

    /// The expansions a context went through, innermost first.
    pub fn marks(&self, mut c: u32) -> impl Iterator<Item = u32> + '_ {
        std::iter::from_fn(move || {
            if c == 0 {
                return None;
            }
            let d = self.ctx[c as usize];
            c = d.parent;
            Some(d.expn)
        })
    }

    /// The macro whose definition produced a `$crate` token with context `c`.
    pub fn dollar_crate_macro(&self, c: u32) -> Option<u32> {
        (c != 0).then(|| self.expn[self.ctx[c as usize].expn as usize].macro_id)
    }

    /// Two identifiers with the same name refer to the same local binding iff their contexts are equal (the
    /// transparency only matters for items, which the resolver compares after removing semi-transparent marks).
    pub fn same_binding(&self, a: u32, b: u32) -> bool {
        a == b
    }
}
