//! Invocations of proc macros: function-like calls (in item rounds and in bodies), attributes on items (the item is
//! replaced by the output: its expansion has the stub's macro id, and the splice emits the output in its place), and
//! derives (each derive's output follows the builtin derives' output of the item, one expansion per item). Which
//! items carry an attribute macro or a custom derive, and the rounds' order, are `driver/attrs.rs`'s (shared with the
//! attribute and derive rules of `macro_rules!`).

use super::input::Piece;
use super::services::Services;
use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::builtins::Call;
use crate::driver::{Diag, Expander, Out, RoundStats, SyntaxError};
use crate::hygiene::{TRANSP_OPAQUE, TRANSP_SEMI};
use crate::tok::*;

/// Statements and expressions, which an attribute macro may stand on in a body (rustc: `proc_macro_hygiene`).
fn is_stmt(kd: u16) -> bool {
    (k::STMT_LET..=k::STMT_MACRO).contains(&kd)
}

fn is_expr(kd: u16) -> bool {
    (k::E_LIT..=k::E_USE).contains(&kd)
}

/// Expressions whose left operand an expression statement's attributes go to (rustc: `#[a] x + y` is `(#[a] x) + y`).
fn is_binary(kd: u16) -> bool {
    matches!(kd, k::E_BINARY | k::E_ASSIGN | k::E_ASSIGN_OP | k::E_CAST)
}

impl Expander {
    /// Holds every proc-macro invocation back (`hold`) or lets them go to the host. The rounds expand proc macros only
    /// when nothing else is left to expand (`round_with`), so the order of the expansions, and the build's output, is
    /// the same whenever the host comes up: a program's front runs while its host is still being built, and holds the
    /// invocations until the bodies that cannot depend on them are done (`concorde-front` `run_with`).
    pub fn pm_hold(&mut self, hold: bool) {
        if let Some(pm) = self.pm.as_mut() {
            pm.hold = hold;
        }
    }

    /// By expander crate id: whether the crate can see a proc macro's output (it is a stub crate or depends on one,
    /// directly or not). The other crates' bodies cannot depend on what the host makes.
    pub fn pm_dependent_crates(&self) -> Vec<bool> {
        let n = self.crates.len();
        let mut dep = vec![false; n];
        let Some(pm) = self.pm.as_ref() else { return dep };
        for &c in pm.crates.keys() {
            if let Some(d) = dep.get_mut(c as usize) {
                *d = true;
            }
        }
        // A fixpoint over the dependency edges: at most one round per crate.
        for _ in 0..n {
            let mut changed = false;
            for c in 0..n {
                if !dep[c] && self.crates[c].deps.iter().any(|d| dep.get(d.1 as usize).copied().unwrap_or(false)) {
                    dep[c] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        dep
    }

    /// The items an attribute macro will consume (found by the scan, not expanded yet): nothing in them expands
    /// before it does, as in rustc, where the outer attribute goes first.
    pub(crate) fn pm_held_items(&self) -> concorde_cpu::FxSet<u32> {
        let Some(pm) = self.pm.as_ref() else { return Default::default() };
        // The items waiting for an attribute proc macro (`attrs.rs`; a `macro_rules!` attribute's are expanded at the
        // start of every round) and the statements and expressions waiting for one.
        let mut out = concorde_cpu::FxSet::default();
        if !self.attr_pending.is_empty() {
            let mut memo = crate::driver::scope::ResolveCtxMemo::default();
            for &i in &self.attr_pending {
                if self.dead[i as usize] == 0
                    && !self.exp_of.contains_key(&i)
                    && matches!(
                        self.attr_macro_of_with(i as usize, Some(&mut memo)),
                        Some((_, crate::driver::attrs::Custom::Pm(_), _))
                    )
                {
                    out.insert(i);
                }
            }
        }
        for &i in &pm.body_targets {
            if self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i) {
                out.insert(i);
            }
        }
        // The roots of the held crates (`pm_hold_crates`): everything in them is below one.
        for c in self.crates.iter().skip(pm.held_from as usize) {
            if c.root != NO_NODE {
                out.insert(c.root);
            }
        }
        out
    }

    /// Whether `node` is one of `held` or inside one.
    pub(crate) fn pm_in_held(&self, node: u32, held: &concorde_cpu::FxSet<u32>) -> bool {
        if held.is_empty() {
            return false;
        }
        let (mut n, mut steps) = (node, 0);
        while n != NO_NODE && steps <= self.arena.len() {
            if held.contains(&n) {
                return true;
            }
            n = self.arena.parent[n as usize];
            steps += 1;
        }
        false
    }

    /// Borrows the proc-macro declaration behind stub macro `m` in O(1) without allocating or cloning.
    #[inline]
    pub(crate) fn pm_decl_ref(&self, m: u32) -> Option<&PmDecl> {
        let pm = self.pm.as_ref()?;
        let info = self.macros.get(m as usize)?;
        if info.crate_id < pm.stub_min || info.crate_id > pm.stub_max {
            return None;
        }
        let decls = pm.crates.get(&info.crate_id)?;
        if let Some(&idx) = pm.decl_idx.get(&(info.crate_id, info.name)) {
            return decls.get(idx);
        }
        let name = self.syms.text(&self.src, info.name);
        decls.iter().find(|d| d.name.as_bytes() == name)
    }

    /// The proc macro behind the stub macro `m`, if it is one.
    pub(crate) fn pm_decl(&self, m: u32) -> Option<PmDecl> {
        self.pm_decl_ref(m).cloned()
    }

    pub(crate) fn pm_is(&self, m: u32) -> bool {
        self.pm_decl_ref(m).is_some()
    }

    /// The hygiene contexts of one expansion of `m` called at token `call_tok` (`CTXS` of them: mixed site, def
    /// site) and the expansion's def-site, call-site and mixed-site spans.
    /// The call site's span runs from `call_tok` to `end_tok` (a call's closing delimiter), as rustc's covers the
    /// whole invocation.
    pub(super) fn pm_begin(&mut self, m: u32, call_tok: u32, end_tok: u32) -> [PmSpan; 3] {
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
            let mut cx = Services { ex: self, node };
            h.expand(d.index, g, attr.as_deref(), &input, &mut cx)
        };
        self.pm_received(node, d, out)
    }

    /// What the host made of an invocation of `d` at `node`: the output tokens, or the error (reported as `pm_run`
    /// says).
    pub(super) fn pm_received(
        &mut self,
        node: u32,
        d: &PmDecl,
        out: Result<PmOut, String>,
    ) -> Result<Vec<PmTok>, String> {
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
        let i = Services { ex: self, node: NO_NODE }.span_info(s);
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
    pub(crate) fn pm_attr_path(&self, lo: usize, hi: usize) -> (crate::driver::chain::CallSegs, bool, usize) {
        use crate::driver::chain::CallSegs;
        let t = &self.toks;
        let mut stack = [(0u32, 0u32); 4];
        let mut len = 0usize;
        let mut heap: Option<Vec<(u32, u32)>> = None;
        let mut i = lo;
        let global = i + 1 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32;
        if global {
            i += 2;
        }
        while i < hi && t.kind[i] == kind::IDENT {
            let seg = (t.aux[i], i as u32);
            if let Some(v) = heap.as_mut() {
                v.push(seg);
            } else if len < stack.len() {
                stack[len] = seg;
                len += 1;
            } else {
                let mut v = Vec::with_capacity(8);
                v.extend_from_slice(&stack);
                v.push(seg);
                heap = Some(v);
            }
            i += 1;
            if i + 2 < hi && t.kind[i] == kind::PUNCT && t.aux[i] == b':' as u32 && t.kind[i + 1] == kind::PUNCT {
                i += 2;
            } else {
                break;
            }
        }
        let segs = match heap {
            Some(v) => CallSegs::Heap(v),
            None => CallSegs::Inline(stack, len as u8),
        };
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

    /// What the attribute node `attr` stands on in a body: the `let` or macro statement it is a leading attribute of,
    /// the leftmost operand of the expression statement it is one of (rustc gives an expression statement's
    /// attributes to it: `#[a] x + y` is `(#[a] x) + y`), or the expression after it and the attributes beside it (the
    /// parser makes an expression's attributes its siblings).
    pub(crate) fn pm_attr_target(&self, attr: usize) -> Option<u32> {
        let a = &self.arena;
        let p = a.parent[attr];
        if p == NO_NODE {
            return None;
        }
        let (p, pk) = (p as usize, a.kind(p as usize));
        if crate::driver::attrs::is_item_kind(pk) {
            return None;
        }
        if is_stmt(pk) && a.children(p).take_while(|&c| a.kind(c) == k::ATTR).any(|c| c == attr) {
            return Some(self.pm_stmt_target(p) as u32);
        }
        // The next sibling after this attribute and any that follow it.
        let mut n = a.end(attr);
        while n < a.len() && a.parent[n] == p as u32 && a.kind(n) == k::ATTR {
            n = a.end(n).max(n + 1);
        }
        (n < a.len() && a.parent[n] == p as u32 && is_expr(a.kind(n))).then_some(n as u32)
    }

    /// What the leading attributes of statement `s` stand on: the statement, unless it is an expression statement of
    /// a binary operator, an assignment or a cast, whose leftmost operand they go to.
    fn pm_stmt_target(&self, s: usize) -> usize {
        let a = &self.arena;
        if !matches!(a.kind(s), k::STMT_EXPR | k::STMT_SEMI) {
            return s;
        }
        match a.children(s).find(|&c| a.kind(c) != k::ATTR) {
            Some(e) if is_binary(a.kind(e)) => self.pm_operand(e),
            _ => s,
        }
    }

    /// The leftmost operand of expression `e`: down the left operands of binary operators, assignments and casts.
    fn pm_operand(&self, mut e: usize) -> usize {
        let a = &self.arena;
        // Each step goes one level down: bounded by the arena.
        for _ in 0..a.len() {
            if !is_binary(a.kind(e)) {
                break;
            }
            match a.children(e).find(|&c| a.kind(c) != k::ATTR) {
                Some(c) if is_expr(a.kind(c)) => e = c,
                _ => break,
            }
        }
        e
    }

    /// The attribute macro body node `n` (a statement or an expression) carries: `(attribute node, macro, content
    /// range, parse entry of the output)`. A `let` or macro statement's are its leading attributes; an expression's the
    /// attributes right before it, or, when it is the leftmost operand of an expression statement, the statement's.
    pub(crate) fn pm_body_attr(&self, n: usize) -> Option<(u32, u32, (usize, usize), u32)> {
        let pm = self.pm.as_ref()?;
        if pm.attr_names.is_empty() || self.dead[n] != 0 {
            return None;
        }
        let a = &self.arena;
        let kd = a.kind(n);
        let leading = |s: usize| -> Vec<usize> { a.children(s).take_while(|&c| a.kind(c) == k::ATTR).collect() };
        let (attrs, entry): (Vec<usize>, u32) = if is_stmt(kd) {
            if self.pm_stmt_target(n) != n {
                return None;
            }
            (leading(n), crate::parse::ENTRY_STMTS)
        } else if is_expr(kd) {
            let p = a.parent[n];
            if p == NO_NODE {
                return None;
            }
            let kids: Vec<usize> = a.children(p as usize).collect();
            let at = kids.iter().position(|&c| c == n)?;
            let mut lo = at;
            while lo > 0 && a.kind(kids[lo - 1]) == k::ATTR {
                lo -= 1;
            }
            if lo < at && !(lo == 0 && is_stmt(a.kind(p as usize))) {
                (kids[lo..at].to_vec(), crate::parse::ENTRY_EXPR)
            } else {
                // The leftmost operand of an expression statement: the statement's attributes.
                let mut c = n;
                let stmt = loop {
                    let p = a.parent[c];
                    if p == NO_NODE {
                        return None;
                    }
                    let (p, pk) = (p as usize, a.kind(p as usize));
                    let first = a.children(p).find(|&x| a.kind(x) != k::ATTR);
                    if first != Some(c) {
                        return None;
                    }
                    if matches!(pk, k::STMT_EXPR | k::STMT_SEMI) && c != n {
                        break p;
                    }
                    if !is_binary(pk) {
                        return None;
                    }
                    c = p;
                };
                (leading(stmt), crate::parse::ENTRY_EXPR)
            }
        } else {
            return None;
        };
        for c in attrs {
            if a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            for (lo, hi) in self.attr_effective(c) {
                let (segs, global, _) = self.pm_attr_path(lo, hi);
                let Some(&(last, _)) = segs.last() else { continue };
                if !pm.attr_names.contains(&last) {
                    continue;
                }
                if let Some(m) = self.resolve_path(n as u32, &segs, global)
                    && self.pm_decl_ref(m).is_some_and(|d| d.kind == ATTR)
                {
                    return Some((c as u32, m, (lo, hi), entry));
                }
            }
        }
        None
    }

    /// Runs the attribute macro `m` (attribute node `attr`, content `lo..hi`) on the body statement or expression
    /// `node`, which it consumes (and the attribute with it): its output appended at the end of the token buffer.
    pub(crate) fn pm_body_attr_run(
        &mut self,
        node: u32,
        m: u32,
        attr: u32,
        (lo, hi): (usize, usize),
    ) -> Result<(), String> {
        let d = self.pm_decl(m).ok_or("not a proc macro")?;
        if d.kind != ATTR {
            return Err(format!("`{}` is not an attribute macro", d.name));
        }
        let (_, _, path_end) = self.pm_attr_path(lo, hi);
        let args = if path_end < hi && kind::is_open(self.toks.kind[path_end]) {
            vec![super::input::Piece::Run(path_end + 1, hi - 1)]
        } else {
            vec![]
        };
        let g = self.pm_begin(m, lo as u32, hi as u32);
        let attr_toks = self.pm_tokens(&args);
        let input = self.pm_tokens(&self.pm_configured(node as usize, false, attr));
        // Consumed: nothing inside it expands any more; an expression's attribute (its sibling) goes with it.
        let end = self.arena.end(node as usize);
        self.dead[node as usize + 1..end].fill(1);
        let attr_end = self.arena.end(attr as usize);
        if !(node as usize..end).contains(&(attr as usize)) {
            self.dead[attr as usize..attr_end].fill(1);
        }
        if let Some(pm) = self.pm.as_mut() {
            pm.body_targets.remove(&node);
        }
        let out = self.pm_run(node, &d, g, Some(attr_toks), input)?;
        self.pm_append(&out, self.crate_of(node)).map(|_| ())
    }

    /// Runs all eligible body proc-macro calls (`pm_bang` and `pm_body_attr`) of a body round in one parallel
    /// `PmHost::expand_many` batch across all host processes. Real `pm_begin` hygiene contexts are allocated in exact
    /// call order BEFORE `expand_many` so `Span::mixed_site().parent()` and `Span::def_site()` resolve their real
    /// parent expansion during host execution.
    pub(crate) fn pm_run_body_batch(
        &mut self,
        batch: &[(u32, u32, Call, u32)],
    ) -> Vec<Option<(PmDecl, Result<PmOut, String>)>> {
        let mut results: Vec<Option<(PmDecl, Result<PmOut, String>)>> = (0..batch.len()).map(|_| None).collect();
        if batch.len() < 2 || self.pm.is_none() {
            return results;
        }
        type PrepItem = (u32, u32, PmDecl, u32, u32, Option<Vec<PmTok>>, Vec<PmTok>);
        let this: &Expander = &*self;
        let prep_one = |&(node, m, call, attr): &(u32, u32, Call, u32)| -> Option<PrepItem> {
            let d = this.pm_decl(m)?;
            let (call_tok, end_tok, attr_toks, input) = if attr == NO_NODE {
                if d.kind != BANG {
                    return None;
                }
                let input = this.pm_tokens(&[super::input::Piece::Run(call.args.0, call.args.1)]);
                (call.path_tok, call.args.1 as u32, None, input)
            } else {
                if d.kind != ATTR {
                    return None;
                }
                let (lo, hi) = call.args;
                let (_, _, path_end) = this.pm_attr_path(lo, hi);
                let args = if path_end < hi && kind::is_open(this.toks.kind[path_end]) {
                    vec![super::input::Piece::Run(path_end + 1, hi - 1)]
                } else {
                    vec![]
                };
                let attr_toks = this.pm_tokens(&args);
                let input = this.pm_tokens(&this.pm_configured(node as usize, false, attr));
                (lo as u32, hi as u32, Some(attr_toks), input)
            };
            Some((node, m, d, call_tok, end_tok, attr_toks, input))
        };
        let prepped: Vec<Option<PrepItem>> = if batch.len() >= 16 {
            const BLOCK: usize = 8;
            let n = batch.len();
            let mut out: Vec<Option<PrepItem>> = (0..n).map(|_| None).collect();
            let slot_ptr = crate::driver::jobs::SyncSlotPtr::new(out.as_mut_ptr());
            let n_blocks = n.div_ceil(BLOCK);
            this.par_each(n_blocks, n * 4, |b| {
                let lo = b * BLOCK;
                let hi = (lo + BLOCK).min(n);
                for idx in lo..hi {
                    let v = prep_one(&batch[idx]);
                    // SAFETY: block `b` exclusively owns `lo..hi` in `out`.
                    unsafe { slot_ptr.write(idx, v) };
                }
            });
            out
        } else {
            batch.iter().map(prep_one).collect()
        };
        let mut idx_map: Vec<usize> = Vec::with_capacity(batch.len());
        let mut decls: Vec<PmDecl> = Vec::with_capacity(batch.len());
        let mut jobs: Vec<PmJob> = Vec::with_capacity(batch.len());
        for (i, item) in prepped.into_iter().enumerate() {
            if let Some((node, m, d, call_tok, end_tok, attr_toks, input)) = item {
                let globals = self.pm_begin(m, call_tok, end_tok);
                let index = d.index;
                idx_map.push(i);
                decls.push(d);
                jobs.push(PmJob { index, globals, attr: attr_toks, input, node });
            }
        }
        if jobs.is_empty() {
            return results;
        }
        let host = self.pm.as_ref().expect("proc macros set up").host.clone();
        self.pm.as_mut().unwrap().invocations += jobs.len();
        let mut raw = {
            let mut h = host.lock().unwrap_or_else(|e| e.into_inner());
            let mut cx = Services { ex: self, node: NO_NODE };
            h.expand_many(&jobs, &mut cx)
        };
        if raw.len() != jobs.len() {
            raw = (0..jobs.len()).map(|_| Err("proc-macro host: outputs missing".into())).collect();
        }
        for ((orig_i, decl), out) in idx_map.into_iter().zip(decls).zip(raw) {
            results[orig_i] = Some((decl, out));
        }
        results
    }

    /// Commits one pre-executed body proc-macro call in exact serial call order: marks body-attribute targets dead
    /// and appends its output tokens (`pm_begin` hygiene contexts were already allocated in `pm_run_body_batch`).
    pub(crate) fn pm_commit_body_batched(
        &mut self,
        node: u32,
        attr: u32,
        decl: PmDecl,
        out: Result<PmOut, String>,
    ) -> Result<(), String> {
        if attr != NO_NODE {
            let end = self.arena.end(node as usize);
            self.dead[node as usize + 1..end].fill(1);
            let attr_end = self.arena.end(attr as usize);
            if !(node as usize..end).contains(&(attr as usize)) {
                self.dead[attr as usize..attr_end].fill(1);
            }
            if let Some(pm) = self.pm.as_mut() {
                pm.body_targets.remove(&node);
            }
        }
        let toks = self.pm_received(node, &decl, out)?;
        self.pm_append(&toks, self.crate_of(node)).map(|_| ())
    }
}
