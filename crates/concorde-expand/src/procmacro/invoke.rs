//! Invocations of proc macros: function-like calls (in item rounds and in bodies), attributes on items (the item is
//! replaced by the output: its expansion has the stub's macro id, and the splice emits the output in its place), and
//! derives (each derive's output follows the builtin derives' output of the item, one expansion per item).

use super::services::Services;
use super::*;
use crate::arena::{NONE as NO_NODE, k};
use crate::builtins::{Call, split_commas};
use crate::driver::{Diag, Expander, Out, RoundStats, SyntaxError};
use crate::hygiene::{TRANSP_OPAQUE, TRANSP_SEMI};
use crate::tok::*;

/// Node kinds an attribute macro may stand on (items of modules, blocks, impls, traits and extern blocks).
fn is_item_kind(kd: u16) -> bool {
    (k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE
}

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
    pub(crate) fn pm_held_items(&self) -> std::collections::HashSet<u32> {
        let Some(pm) = self.pm.as_ref() else { return Default::default() };
        let mut held: std::collections::HashSet<u32> = pm
            .attr_pending
            .iter()
            .chain(&pm.body_targets)
            .copied()
            .filter(|&i| self.dead[i as usize] == 0 && !self.exp_of.contains_key(&i))
            .collect();
        // The roots of the held crates (`pm_hold_crates`): everything in them is below one.
        let from = pm.held_from as usize;
        held.extend(self.crates.iter().skip(from).map(|c| c.root).filter(|&r| r != NO_NODE));
        held
    }

    /// Whether `node` is one of `held` or inside one.
    pub(crate) fn pm_in_held(&self, node: u32, held: &std::collections::HashSet<u32>) -> bool {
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
            let mut cx = Services { ex: self, node };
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
    fn pm_attr_path(&self, lo: usize, hi: usize) -> (Vec<(u32, u32)>, bool, usize) {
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

    /// The first attribute of item `n` naming an attribute macro: `(attribute node, macro, its content's range)`.
    fn pm_attr_of(&self, n: usize) -> Option<(u32, u32, (usize, usize))> {
        let pm = self.pm.as_ref()?;
        let a = &self.arena;
        for c in a.children(n) {
            if a.kind(c) != k::ATTR || a.flags(c) & 1 != 0 || self.dead[c] != 0 {
                continue;
            }
            for (lo, hi) in self.attr_effective(c) {
                let (segs, global, _) = self.pm_attr_path(lo, hi);
                let Some(&(last, _)) = segs.last() else { continue };
                if !pm.attr_names.contains(&last) {
                    continue;
                }
                if let Some(m) = self.resolve_path(n as u32, &segs, global)
                    && self.pm_decl(m).is_some_and(|d| d.kind == ATTR)
                {
                    return Some((c as u32, m, (lo, hi)));
                }
            }
        }
        None
    }

    /// Queues the items among the node ranges just scanned that carry an attribute macro (`kill_scan`), and the
    /// statements and expressions of bodies that do (for the body rounds, with the macro calls).
    pub(crate) fn pm_scan(&mut self, ranges: &[(usize, usize)]) {
        if self.pm.as_ref().is_none_or(|p| p.attr_names.is_empty()) {
            return;
        }
        let (mut found, mut targets) = (vec![], vec![]);
        for &(lo, hi) in ranges {
            for n in lo..hi.min(self.arena.len()) {
                if self.dead[n] != 0 {
                    continue;
                }
                let kd = self.arena.kind(n);
                if is_item_kind(kd) {
                    if self.pm_attr_of(n).is_some() {
                        found.push(n as u32);
                    }
                } else if kd == k::ATTR
                    && let Some(t) = self.pm_attr_target(n)
                    && self.pm_body_attr(t as usize).is_some_and(|b| b.0 == n as u32)
                {
                    targets.push(t);
                }
            }
        }
        let pm = self.pm.as_mut().unwrap();
        pm.attr_pending.extend(found);
        pm.body_targets.extend(targets.iter().copied());
        self.body_pending.extend(targets);
    }

    /// What the attribute node `attr` stands on in a body: the `let` or macro statement it is a leading attribute of,
    /// the leftmost operand of the expression statement it is one of (rustc gives an expression statement's
    /// attributes to it: `#[a] x + y` is `(#[a] x) + y`), or the expression after it and the attributes beside it (the
    /// parser makes an expression's attributes its siblings).
    fn pm_attr_target(&self, attr: usize) -> Option<u32> {
        let a = &self.arena;
        let p = a.parent[attr];
        if p == NO_NODE {
            return None;
        }
        let (p, pk) = (p as usize, a.kind(p as usize));
        if is_item_kind(pk) {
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
                    && self.pm_decl(m).is_some_and(|d| d.kind == ATTR)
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

    /// The attribute macros queued by the scan: each item's output replaces it (`Out` with the stub's macro id).
    pub(crate) fn pm_attrs(&mut self, outs: &mut Vec<Out>, st: &mut RoundStats) {
        let Some(pm) = self.pm.as_mut() else { return };
        let mut items = std::mem::take(&mut pm.attr_pending);
        items.sort_unstable();
        items.dedup();
        for item in items {
            let n = item as usize;
            if self.dead[n] != 0 || self.exp_of.contains_key(&item) {
                continue;
            }
            let Some((attr, m, (lo, hi))) = self.pm_attr_of(n) else { continue };
            let Some(d) = self.pm_decl(m) else { continue };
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
            match self.pm_run(item, &d, g, Some(attr_toks), input).and_then(|o| self.pm_append(&o, self.crate_of(item)))
            {
                Ok((lo, hi)) => {
                    outs.push(Out::new(lo as u32, hi as u32, item, m, 0, g[2].ctx, (0, 0)));
                    st.invocations += 1;
                }
                Err(msg) => {
                    self.diags.push(Diag { node: item, msg });
                    st.failed += 1;
                }
            }
        }
    }

    /// The proc-macro derives of `item`: `(index in its derive list, macro, first token of the path)`.
    pub(crate) fn pm_derives_of(&self, item: usize) -> Vec<(u32, u32, u32)> {
        let Some(pm) = self.pm.as_ref() else { return vec![] };
        if pm.derive_names.is_empty() {
            return vec![];
        }
        let t = &self.toks;
        let mut out = vec![];
        let mut k = 0u32;
        for (lo, hi) in self.effective_attrs(item) {
            let Some(name) = self.derive_head(lo, hi) else { continue };
            for (a, b) in split_commas(t, name + 2, hi - 1) {
                if !(a..b).any(|i| t.kind[i] == kind::IDENT) {
                    continue;
                }
                let (segs, global, _) = self.pm_attr_path(a, b);
                if let Some(&(last, _)) = segs.last()
                    && pm.derive_names.contains(&last)
                    && let Some(m) = self.resolve_path(item as u32, &segs, global)
                    && self.pm_decl(m).is_some_and(|d| d.kind == DERIVE)
                {
                    out.push((k, m, a as u32));
                }
                k += 1;
            }
        }
        out
    }

    /// The derives of a round split into the items with a proc-macro derive and the others.
    pub(crate) fn pm_split_derives(&self, items: Vec<u32>) -> (Vec<u32>, Vec<u32>) {
        if self.pm.is_none() {
            return (vec![], items);
        }
        items.into_iter().partition(|&i| !self.pm_derives_of(i as usize).is_empty())
    }

    /// The derives of `items` (each with a proc-macro derive): the builtin derives' output (`derives_on_cpu`, which
    /// leaves the proc-macro ones out), then each proc-macro derive's output, as one expansion of the item.
    pub(crate) fn pm_derives(&mut self, items: &[u32], outs: &mut Vec<Out>, st: &mut RoundStats) {
        for &item in items {
            let before = outs.len();
            let failed = self.derives_on_cpu(&[item], outs);
            let mut o = if outs.len() > before {
                outs.pop().unwrap()
            } else {
                let at = self.toks.len() as u32;
                Out::new(at, at, item, NO_NODE, 0, 0, (0, 0))
            };
            debug_assert_eq!(o.hi as usize, self.toks.len());
            let mut ok = failed == 0;
            let input = self.pm_derive_input(item as usize);
            for (_, m, path_tok) in self.pm_derives_of(item as usize) {
                let Some(d) = self.pm_decl(m) else { continue };
                let g = self.pm_begin(m, path_tok, path_tok);
                match self
                    .pm_run(item, &d, g, None, input.clone())
                    .and_then(|t| self.pm_append(&t, self.crate_of(item)))
                {
                    Ok(_) => st.derives += 1,
                    Err(msg) => {
                        self.diags.push(Diag { node: item, msg });
                        ok = false;
                    }
                }
            }
            o.hi = self.toks.len() as u32;
            if !ok {
                st.failed += 1;
            }
            outs.push(o);
        }
    }
}
