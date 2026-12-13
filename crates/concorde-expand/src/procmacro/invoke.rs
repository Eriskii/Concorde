//! Invocations of proc macros: function-like calls (in item rounds and in bodies), attributes on items (the item is
//! replaced by the output: its expansion has the stub's macro id, and the splice emits the output in its place), and
//! derives (each derive's output follows the builtin derives' output of the item, one expansion per item). Which
//! items carry an attribute macro or a custom derive, and the rounds' order, are `driver/attrs.rs`'s (shared with the
//! attribute and derive rules of `macro_rules!`).

use super::input::Piece;
use super::services::Services;
use super::*;
use crate::arena::NONE as NO_NODE;
use crate::builtins::Call;
use crate::driver::{Diag, Expander, Out, RoundStats, SyntaxError};
use crate::hygiene::{TRANSP_OPAQUE, TRANSP_SEMI};
use crate::tok::*;

impl Expander {
    /// The proc macro behind the stub macro `m`, if it is one.
    pub(crate) fn pm_decl(&self, m: u32) -> Option<PmDecl> {
        let pm = self.pm.as_ref()?;
        let info = self.macros.get(m as usize)?;
        let decls = pm.crates.get(&info.crate_id)?;
        let name = self.sym_text(info.name);
        decls.iter().find(|d| d.name == name).cloned()
    }

    pub(crate) fn pm_is(&self, m: u32) -> bool {
        self.pm.is_some() && self.pm_decl(m).is_some()
    }

    /// The hygiene contexts of one expansion of `m` called at token `call_tok` (`CTXS` of them: mixed site, def
    /// site) and the expansion's def-site, call-site and mixed-site spans.
    /// The call site's span runs from `call_tok` to `end_tok` (a call's closing delimiter), as rustc's covers the
    /// whole invocation.
    fn pm_begin(&mut self, m: u32, call_tok: u32, end_tok: u32) -> [PmSpan; 3] {
        let call_ctx = self.toks.ctx[call_tok as usize];
        let (_, mixed) = self.hyg.begin(m, TRANSP_SEMI, &[call_ctx], call_tok, call_ctx);
        let (_, def) = self.hyg.begin(m, TRANSP_OPAQUE, &[0], call_tok, call_ctx);
        let mut s = self.pm_span(call_tok as usize);
        let e = self.pm_span(end_tok as usize);
        if e.file == s.file && e.hi > s.hi {
            s.hi = e.hi;
        }
        [PmSpan { ctx: def, ..s }, PmSpan { ctx: call_ctx, ..s }, PmSpan { ctx: mixed, ..s }]
    }

    /// Runs macro `d` on the host. Its warnings go to stderr; an error (a panic, an error diagnostic) fails the build
    /// (`syntax_errors`, which the front stops at) and the expansion.
    fn pm_run(
        &mut self,
        node: u32,
        d: &PmDecl,
        g: [PmSpan; 3],
        attr: Option<Vec<PmTok>>,
        input: Vec<PmTok>,
    ) -> Result<Vec<PmTok>, String> {
        let host = self.pm.as_ref().ok_or("no proc-macro host")?.host.clone();
        self.pm.as_mut().unwrap().invocations += 1;
        let out = {
            let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut cx = Services { ex: self };
            h.expand(d.index, g, attr.as_deref(), &input, &mut cx)
        };
        let fail = |ex: &mut Expander, msg: String| {
            let token = ex.arena.tok_lo.get(node as usize).copied().unwrap_or(0);
            // `error: `: the front reports it as it is, not as a parse error.
            ex.syntax_errors.push(SyntaxError { token, call: NO_NODE, message: format!("error: {msg}") });
            msg
        };
        let out = match out {
            Ok(o) => o,
            Err(e) => return Err(fail(self, e)),
        };
        let mut err = None;
        for (level, msg, spans) in &out.diags {
            let at = spans.first().map_or(String::new(), |s| self.pm_where(*s));
            match level {
                0 => err = err.or(Some(format!("{msg}{at}"))),
                1 => eprintln!("warning: {msg}{at}"),
                2 => eprintln!("note: {msg}{at}"),
                _ => eprintln!("help: {msg}{at}"),
            }
        }
        match out.tokens {
            Ok(_) if err.is_some() => Err(fail(self, err.unwrap())),
            Ok(t) => Ok(t),
            Err(p) => {
                let what = if d.kind == DERIVE { "proc-macro derive" } else { "custom attribute" };
                let what = if d.kind == BANG { "proc macro" } else { what };
                let msg = match p {
                    Some(m) => format!("{what} panicked\n  = help: message: {m}"),
                    None => format!("{what} panicked"),
                };
                Err(fail(self, msg))
            }
        }
    }

    /// ` (file:line:col)` of a span, for messages.
    fn pm_where(&mut self, s: PmSpan) -> String {
        if s.file == NO_FILE {
            return String::new();
        }
        let i = Services { ex: self }.span_info(s);
        format!(" (at {}:{}:{})", i.file, i.line, i.col)
    }

    /// A function-like call of `m` at `node` (`call` its arguments): the output appended at the end of the token
    /// buffer, its range returned.
    pub(crate) fn pm_bang(&mut self, node: u32, m: u32, call: &Call) -> Result<(usize, usize), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let g = self.pm_begin(m, call.path_tok, call.args.1 as u32);
        if d.kind != BANG {
            return Err(format!("`{}` is not a function-like proc macro", d.name));
        }
        let input = self.pm_tokens(&[super::input::Piece::Run(call.args.0, call.args.1)]);
        let out = self.pm_run(node, &d, g, None, input)?;
        self.pm_append(&out, self.crate_of(node))
    }

    /// The function-like proc-macro calls of an item round, in node order.
    pub(crate) fn pm_calls(&mut self, calls: &[(u32, u32, Call)], outs: &mut Vec<Out>, st: &mut RoundStats) {
        for &(node, m, ref call) in calls {
            match self.pm_bang(node, m, call) {
                Ok((lo, hi)) => {
                    let args = (call.args.0 as u32, call.args.1 as u32);
                    outs.push(Out::new(lo as u32, hi as u32, node, m, 0, 0, args));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node, msg });
                    st.failed += 1;
                }
            }
        }
    }

    /// The path of an attribute's content `lo..hi` (`a::b` before its arguments): `(segments, global, end)`.
    pub(crate) fn pm_attr_path(&self, lo: usize, hi: usize) -> (Vec<(u32, u32)>, bool, usize) {
        let t = &self.toks;
        let mut segs = vec![];
        let mut i = lo;
        let global = i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32;
        if global {
            i += 2;
        }
        while i < hi && t.kind[i] == kind::IDENT {
            segs.push((t.aux[i], i as u32));
            i += 1;
            if i + 2 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.kind[i + 1] == kind::PUNCT {
                i += 2;
            } else {
                break;
            }
        }
        (segs, global, i)
    }

    /// The attribute `attr` of `item` (content `lo..hi`) invoking the attribute proc macro `m`: the output appended,
    /// an `Out` with the stub's macro id (the splice emits the output in the item's place).
    pub(crate) fn pm_attr(&mut self, item: u32, attr: u32, m: u32, (lo, hi): (usize, usize)) -> Result<Out, String> {
        let n = item as usize;
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let (_, _, path_end) = self.pm_attr_path(lo, hi);
        // `#[attr(args)]`: the arguments inside the delimiters; `#[attr]`: none.
        let args = if path_end < hi && kind::is_open(self.toks.kind[path_end]) {
            vec![super::input::Piece::Run(path_end + 1, hi - 1)]
        } else {
            vec![]
        };
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_tokens(&args);
        let pieces = self.pm_configured(n, false, attr);
        let input = self.pm_tokens(&pieces);
        // The item is consumed: nothing inside it is expanded any more.
        let end = self.arena.end(n);
        self.dead[n + 1..end].fill(1);
        let (lo, hi) =
            self.pm_run(item, &d, g, Some(attr_toks), input).and_then(|o| self.pm_append(&o, self.crate_of(item)))?;
        Ok(Out::new(lo as u32, hi as u32, item, m, 0, g[2].ctx, (0, 0)))
    }

    /// The derive proc macro `m` (its path at `path_tok`) on `item`, whose configured tokens are `pieces`: the output
    /// appended.
    pub(crate) fn pm_derive(&mut self, item: u32, m: u32, path_tok: u32, pieces: &[Piece]) -> Result<(), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        let g = self.pm_begin(m, path_tok, path_tok);
        let input = self.pm_tokens(pieces);
        self.pm_run(item, &d, g, None, input).and_then(|t| self.pm_append(&t, self.crate_of(item))).map(|_| ())
    }
}
