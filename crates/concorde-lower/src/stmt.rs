//! Statements, `let`, `match`, `for`.

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_check::ast::k;
use concorde_codegen::ir::{Block, Slot};
use concorde_codegen::opcodes::*;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::tcx::FxMap;

const BSEARCH_MIN_KEYS: usize = 6;

enum BSearchMode {
    Int { ir_ty: u8, signed: bool },
    Enum { enum_ty: u32, peel_ref: bool },
}

struct BSearchArm {
    arm: u32,
    pat: u32,
    blk: Block,
    has_inner: bool,
}

struct BSearchRun {
    mode: BSearchMode,
    run_len: usize,
    arm_blks: Vec<BSearchArm>,
    /// `(signed_key, raw_bits, target_block)`, strictly sorted ascending by key.
    entries: Vec<(i64, u64, Block)>,
}

/// Pure balanced binary-search partition plan (unit-testable without `Fx`/`ModuleBuf`).
#[cfg(test)]
fn bsearch_partition_order(keys: &[u64]) -> Vec<u64> {
    fn rec(s: &[u64], out: &mut Vec<u64>) {
        if s.is_empty() {
            return;
        }
        if s.len() <= 2 {
            out.extend_from_slice(s);
            return;
        }
        let mid = s.len() / 2;
        out.push(s[mid]);
        rec(&s[mid + 1..], out);
        rec(&s[..mid], out);
    }
    let mut out = Vec::with_capacity(keys.len());
    rec(keys, &mut out);
    out
}

impl Fx<'_, '_, '_> {
    pub fn stmt(&mut self, c: u32) -> R<()> {
        let mark = self.temps.len();
        self.coro_stmt_begin();
        match self.nk(c) {
            k::STMT_LET => self.let_stmt(c)?,
            k::STMT_EXPR | k::STMT_SEMI => {
                let kids = self.kids(c);
                if kids.is_empty() {
                    // Empty macro expansion in statement position.
                } else if kids.iter().any(|&k_| matches!(self.nk(k_), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI)) {
                    for k_ in kids {
                        if matches!(self.nk(k_), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                            self.stmt(k_)?;
                        } else {
                            let (v, t) = self.expr_t(k_)?;
                            if self.cx.needs_drop(t) {
                                let tl = self.tl(t)?;
                                let p = self.v_place(v, &tl);
                                self.reg_temp(p, t);
                            }
                        }
                    }
                } else {
                    let e = kids[0];
                    let (v, t) = self.expr_t(e)?;
                    // (A zero-sized value with drop glue, `B;` for a unit struct with a `Drop` impl, is dropped too.)
                    if self.cx.needs_drop(t) {
                        let tl = self.tl(t)?;
                        let p = self.v_place(v, &tl);
                        self.reg_temp(p, t);
                    }
                }
            }
            kd => return Err(format!("unsupported statement {}", concorde_check::ast::k::kind_name(kd))),
        }
        if std::mem::take(&mut self.hold_temps) {
            // A `super let` outside an extended block: what it made belongs to the statement around the block, at that
            // statement's depth (for exits and unwinding).
            let depth =
                self.level_stack.last().copied().flatten().unwrap_or(self.scopes.len().saturating_sub(2) as u32);
            for e in &mut self.temps[mark..] {
                e.depth = depth;
            }
            self.coro_stmt_end(true);
            return Ok(());
        }
        self.flush_temps(mark)?;
        self.coro_stmt_end(false);
        Ok(())
    }

    fn let_stmt(&mut self, c: u32) -> R<()> {
        // A `super let`'s binding outlives its block (to the statement around it, or the scope of the `let` that
        // extends it): in a coroutine its storage does not end with the block (`coro_scoped`).
        let sup = self.fl(c) & k::F_SUPER != 0;
        let saved = self.coro.as_mut().map(|co| std::mem::replace(&mut co.super_let, sup));
        let r = self.let_stmt_in(c);
        if let (Some(co), Some(s)) = (self.coro.as_mut(), saved) {
            co.super_let = s;
        }
        // (Set once its initializer is done: a `super let` in it consumed its own.)
        self.hold_temps = self.fl(c) & k::F_SUPER != 0 && !self.super_ext;
        r
    }

    fn let_stmt_in(&mut self, c: u32) -> R<()> {
        let kids = self.kids(c);
        let fl = self.fl(c);
        let pat = kids[0];
        let mut idx = 1;
        if fl & k::F_HAS_TY != 0 {
            idx += 1;
        }
        let init = if fl & k::F_LET_INIT != 0 { Some(kids[idx]) } else { None };
        let else_blk = if fl & k::F_LET_ELSE != 0 { Some(*kids.last().unwrap()) } else { None };
        let ty = self.tb.pexp[pat as usize];
        let ty = if ty == 0 { self.nty(pat)? } else { self.mono(ty)? };
        let simple = self.nk(pat) == k::PAT_IDENT
            && self.tb.body.res[pat as usize] == 0
            && self.fl(pat) & k::F_HAS_SUB == 0
            && self.binding_mode(pat, ty)? == 0;
        // The initializer is an extending context (`expr_raw`): temporaries under `&` reached through extending
        // expressions live to the end of the `let`'s scope, dropped after its bindings.
        let si = self.scopes.len() - 1;
        let saved = (self.extending, self.extend_to, self.ext_at);
        // A `super let` in a block no `let` extends (`pin!(..)` as an argument; rustc 1.99, #145784): its initializer
        // is not an extending expression, nor a temporary scope: its temporaries and its binding are the statement's
        // around the block (`stmt` holds them; a terminating block drops them at its end, `block_expr`), the binding
        // dropped first.
        let held = fl & k::F_SUPER != 0 && !self.super_ext;
        if fl & k::F_SUPER != 0 && simple && !held {
            return self.super_let(pat, ty, init);
        }
        if simple {
            let at = self.scopes[si].len();
            let pl = self.declare_local(pat, ty)?;
            let ent = (held && self.scopes[si].len() > at).then(|| self.scopes[si].remove(at));
            if let Some(e) = init {
                self.extending = !held && self.extending_expr(e)?;
                (self.extend_to, self.ext_at) = (si, Some((si, at)));
                // While the initializer runs the binding is no entry of landing pads (its flag is still clear): rustc
                // schedules a binding's drop once its initializer is done.
                let own = self.scopes[si].get(at).filter(|_| ent.is_none()).map(|e| e.seq);
                let mark = self.dropping.len();
                self.dropping.extend(own);
                let r = self.expr_to(e, pl);
                self.dropping.truncate(mark);
                (self.extending, self.extend_to, self.ext_at) = saved;
                r?;
                self.set_local_flag(pat);
            }
            if let Some(e) = ent {
                self.temps.push(e);
            }
            return Ok(());
        }
        // `let _ = place;` reads nothing and moves nothing (a closure's `let _ = x;` does not even capture `x`); in a
        // coroutine it is a use of the local all the same (rustc's `PlaceMention`: live there).
        if let Some(e) = init
            && self.nk(pat) == k::PAT_WILD
            && else_blk.is_none()
            && self.is_plain_local_path(e)
        {
            if self.coro.is_some()
                && let Some(v) = self.root_local(e)
                && let Ok((crate::fx::Pl { b: crate::fx::Base::Obj(o), .. }, _)) = self.local_place(v)
            {
                self.coro_event(crate::coro_live::EV_USE, o);
            }
            return Ok(());
        }
        let Some(e) = init else {
            // `let (a, b);`: the bindings are declared, each assigned later.
            return self.declare_uninit(pat);
        };
        let mark = self.temps.len();
        let ext_mark = self.scopes[si].len();
        self.extending = !held && self.extending_expr(e)?;
        // (A `super let` in a block a `let` extends extends to that `let`'s scope.)
        if fl & k::F_SUPER == 0 {
            (self.extend_to, self.ext_at) = (si, None);
        }
        // The initializer's value is a temporary of the statement, or of the scope when the pattern binds by `ref`
        // (rustc's `is_binding_pat`); bindings by value move parts out of it.
        let r = self.scrutinee(e, self.is_binding_pat(pat));
        (self.extending, self.extend_to, self.ext_at) = saved;
        let (pl, t, origin) = r?;
        if let Some(eb) = else_blk {
            let fail = self.b.new_block();
            let ok = self.b.new_block();
            self.test_pat(pat, pl, t, fail)?;
            if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
                self.forget_variants(*v, path, pat, t);
            }
            self.goto(ok);
            self.b.place(fail);
            // The initializer's temporaries, extended ones too, are dropped before the `else` block runs.
            let mut ents: Vec<_> = self.temps[mark..].iter().chain(&self.scopes[si][ext_mark..]).copied().collect();
            ents.sort_by_key(|e| e.seq);
            self.drop_ents(&ents)?;
            self.expr_into(eb, None)?;
            self.b.trap();
            self.b.block();
            self.b.place(ok);
        }
        self.bind_pat(pat, pl, t, origin)
    }

    /// `super let x = init;` (std's `pin!`) in a block that a `let` initializer extends: the binding lives as long as
    /// a temporary of the block's value would, to the end of that `let`'s scope (dropped after its bindings), and the
    /// initializer is extending too, its extended temporaries dropped after the binding. (In a block nothing extends,
    /// `let_stmt_in` holds it for the statement around the block.)
    fn super_let(&mut self, pat: u32, ty: u32, init: Option<u32>) -> R<()> {
        let si = self.scopes.len() - 1;
        let at = self.scopes[si].len();
        let pl = self.declare_local(pat, ty)?;
        let ent = (self.scopes[si].len() > at).then(|| self.scopes[si].remove(at));
        if let Some(e) = init {
            let saved = self.extending;
            self.extending = self.extending_expr(e)?;
            let r = self.expr_to(e, pl);
            self.extending = saved;
            r?;
            self.set_local_flag(pat);
        }
        if let Some(e) = ent {
            self.extend_ent(e);
        }
        Ok(())
    }

    /// rustc's `is_binding_pat`: the pattern binds by explicit `ref` somewhere (not below a by-value `x @`).
    fn is_binding_pat(&self, p: u32) -> bool {
        match self.nk(p) {
            k::PAT_IDENT => self.tb.body.res[p as usize] == 0 && self.fl(p) & k::F_PAT_REF != 0,
            k::PAT_FIELD if self.fl(p) & k::F_SHORTHAND != 0 => self.fl(p) & k::F_PAT_REF != 0,
            k::PAT_FIELD
            | k::PAT_STRUCT
            | k::PAT_SLICE
            | k::PAT_OR
            | k::PAT_TUPLE_STRUCT
            | k::PAT_TUPLE
            | k::PAT_BOX
            | k::PAT_PAREN => self.kids(p).into_iter().any(|c| self.is_binding_pat(c)),
            _ => false,
        }
    }

    /// A path to a local (through parentheses) without adjustments.
    fn is_plain_local_path(&self, e: u32) -> bool {
        match self.nk(e) {
            k::E_PAREN => self.is_plain_local_path(self.kids(e)[0]),
            k::E_PATH => {
                concorde_resolve::consts::res::class(self.tb.body.res[e as usize])
                    == concorde_resolve::consts::res::LOCAL
                    && self.tb.adj.get(&e).is_none_or(|a| a.is_empty())
            }
            _ => false,
        }
    }

    /// Declares the bindings of a `let` pattern without an initializer (identifiers inside tuples and parentheses).
    fn declare_uninit(&mut self, pat: u32) -> R<()> {
        match self.nk(pat) {
            k::PAT_IDENT if self.tb.body.res[pat as usize] == 0 && self.fl(pat) & k::F_HAS_SUB == 0 => {
                let t = self.nty(pat)?;
                self.declare_local(pat, t).map(|_| ())
            }
            k::PAT_TUPLE | k::PAT_PAREN => self.kids(pat).into_iter().try_for_each(|p| self.declare_uninit(p)),
            k::PAT_WILD => Ok(()),
            // `let (x, Ok(y) | Err(y));`: the first alternative's bindings, in its order, which the others' share.
            k::PAT_OR => {
                let alts = self.kids(pat);
                let mut first = vec![];
                self.pat_names(alts[0], &mut first);
                for &(_, node) in &first {
                    let t = self.nty(node)?;
                    let r = self.binding_root(node);
                    self.declare_local(r, t)?;
                }
                for &a in &alts[1..] {
                    let mut names = vec![];
                    self.pat_names(a, &mut names);
                    for (nm, node) in names {
                        if let Some(&(_, n0)) = first.iter().find(|x| x.0 == nm) {
                            let (r0, r) = (self.binding_root(n0), self.binding_root(node));
                            if r != r0 {
                                self.or_alias.insert(r, r0);
                            }
                        }
                    }
                }
                Ok(())
            }
            // `let Type { field: _, .. };` (memoffset's field check) and other irrefutable patterns: their bindings
            // (often none) are declared, uninitialized.
            k::PAT_STRUCT | k::PAT_TUPLE_STRUCT | k::PAT_SLICE | k::PAT_REF => {
                let mut names = vec![];
                self.pat_names(pat, &mut names);
                for (_, node) in names {
                    let t = self.nty(node)?;
                    let r = self.binding_root(node);
                    self.declare_local(r, t)?;
                }
                Ok(())
            }
            kd => Err(format!("`let` without an initializer binds a {} pattern", k::kind_name(kd))),
        }
    }

    pub fn match_expr(&mut self, n: u32) -> R<V> {
        let t = self.nty(n)?;
        let (dst, tl) = self.result_dst_at(n, t)?;
        let kids = self.kids(n);
        let scr = kids[0];
        // The scrutinee is not an extending context; the arms are.
        let ext = std::mem::replace(&mut self.extending, false);
        let r = self.scrutinee(scr, false);
        self.extending = ext;
        let (pl, sty, origin) = r?;
        // A scrutinee of type `!` (`match return () { () => .. }`) did not finish: the arms are unreachable.
        if self.cx.tkind(sty) == tk::NEVER {
            self.b.trap();
            self.b.block();
            return Ok(self.finish_result(dst, &tl));
        }
        let end = self.b.new_block();
        let arms: Vec<u32> = kids[1..].iter().copied().filter(|&a| self.nk(a) == k::ARM).collect();
        let mut i = 0usize;
        while i < arms.len() {
            if let Some(run) = self.collect_bsearch_run(&arms[i..], sty)? {
                let (val, ir_ty, signed) = match run.mode {
                    BSearchMode::Int { ir_ty, signed } => (self.ld(pl, ir_ty), ir_ty, signed),
                    BSearchMode::Enum { enum_ty, peel_ref } => {
                        let disp_pl = if peel_ref {
                            let r_tl = self.tl(sty)?;
                            let rv = self.load_v(pl, &r_tl);
                            let (rd, rm) = self.ptr_parts(rv, sty)?;
                            crate::fx::Pl { b: crate::fx::Base::Ptr(rd), off: 0, meta: rm }
                        } else {
                            pl
                        };
                        (self.variant_index(disp_pl, enum_ty)?, TY_I64, false)
                    }
                };
                let after_run = self.b.new_block();
                self.emit_bsearch_tree(val, ir_ty, signed, &run.entries, after_run);
                for ba in run.arm_blks {
                    self.b.place(ba.blk);
                    self.match_arm_bsearch(
                        ba.arm,
                        ba.pat,
                        pl,
                        sty,
                        origin.clone(),
                        dst,
                        end,
                        after_run,
                        ba.has_inner,
                    )?;
                }
                self.b.place(after_run);
                i += run.run_len;
                continue;
            }
            let arm = arms[i];
            i += 1;
            let ak = self.kids(arm);
            let pat = ak[0];
            // rustc runs a guard once for each alternative of an or-pattern that matches (`_ | _ if let _ = f() && g`):
            // each alternative is a candidate of its own, with the guard and, when it holds, the arm.
            let mut top = pat;
            while self.nk(top) == k::PAT_PAREN {
                top = self.kids(top)[0];
            }
            if self.fl(arm) & k::F_HAS_GUARD != 0 && self.nk(top) == k::PAT_OR {
                self.or_link(top);
                for alt in self.kids(top) {
                    self.match_arm(arm, alt, pl, sty, origin.clone(), dst, end)?;
                }
                continue;
            }
            self.match_arm(arm, pat, pl, sty, origin.clone(), dst, end)?;
            // An unguarded `_` or binding matches everything: rustc lowers no arm after it, so no binding there moves
            // a part of the scrutinee (`match [a, b] { _ => .., [x, y] => .. }` drops the array in order).
            let irrefutable = match self.nk(top) {
                k::PAT_WILD => true,
                k::PAT_IDENT => self.tb.body.res[top as usize] == 0 && self.fl(top) & k::F_HAS_SUB == 0,
                _ => false,
            };
            if irrefutable && self.fl(arm) & k::F_HAS_GUARD == 0 {
                break;
            }
        }
        self.b.trap();
        self.b.block();
        self.b.place(end);
        Ok(self.finish_result(dst, &tl))
    }

    /// Scans a contiguous prefix of guard-free `arms` eligible for balanced `O(log2 N)` binary-search dispatch on
    /// either a scalar integer/`char` scrutinee or a multi-variant `enum` (or `&Enum`/`&mut Enum`) discriminant.
    fn collect_bsearch_run(&mut self, arms: &[u32], sty: u32) -> R<Option<BSearchRun>> {
        if arms.len() < 2 {
            return Ok(None);
        }
        let kd = self.cx.tkind(sty);
        let mode = if matches!(kd, tk::INT | tk::UINT | tk::CHAR)
            && let Some((ir_ty, signed)) = self.cx.tint(sty)
            && matches!(ir_ty, TY_I8 | TY_I16 | TY_I32 | TY_I64)
        {
            BSearchMode::Int { ir_ty, signed }
        } else if kd == tk::ADT && self.cx.w.kind(self.cx.ent(sty)[1]) == dk::ENUM {
            let tl = self.tl(sty)?;
            if matches!(tl.l.variants, concorde_layout::data::Variants::Multiple { .. }) {
                BSearchMode::Enum { enum_ty: sty, peel_ref: false }
            } else {
                return Ok(None);
            }
        } else if matches!(kd, tk::REF | tk::REF_MUT)
            && let Some(pt) = self.cx.pointee(sty)
            && self.cx.tkind(pt) == tk::ADT
            && self.cx.w.kind(self.cx.ent(pt)[1]) == dk::ENUM
        {
            let tl = self.tl(pt)?;
            if matches!(tl.l.variants, concorde_layout::data::Variants::Multiple { .. }) {
                BSearchMode::Enum { enum_ty: pt, peel_ref: true }
            } else {
                return Ok(None);
            }
        } else {
            return Ok(None);
        };

        let mut seen: FxMap<u64, bool> = FxMap::default();
        let mut raw_arms: Vec<(u32, u32, bool)> = Vec::new();
        let mut raw_entries: Vec<(i64, u64, usize)> = Vec::new();
        let mut arm_keys: Vec<(i64, u64)> = Vec::new();
        let mut run_len = 0usize;

        for &arm in arms {
            if self.fl(arm) & k::F_HAS_GUARD != 0 {
                break;
            }
            let pat = self.kids(arm)[0];
            let mut top = pat;
            let mut outer_adj = false;
            while self.nk(top) == k::PAT_PAREN {
                if self.tb.padj.get(&top).copied().unwrap_or(0) != 0 {
                    outer_adj = true;
                    break;
                }
                top = self.kids(top)[0];
            }
            if outer_adj {
                break;
            }
            arm_keys.clear();
            let has_inner = match mode {
                BSearchMode::Int { ir_ty, signed } => {
                    if !self.extract_int_keys(top, ir_ty, signed, &mut arm_keys) {
                        break;
                    }
                    false
                }
                BSearchMode::Enum { peel_ref, .. } => {
                    let Some(inner) = self.extract_enum_keys(top, peel_ref, &mut arm_keys) else {
                        break;
                    };
                    inner
                }
            };
            if arm_keys.is_empty() {
                break;
            }
            // If any key collides with an earlier arm that had inner sub-patterns (e.g. `Some(0)` followed by
            // `Some(x)`), stop the binary-search run right here so failing `Some(0)` falls through to `after_run`.
            if arm_keys.iter().any(|&(_, raw)| seen.get(&raw) == Some(&true)) {
                break;
            }
            let arm_idx = raw_arms.len();
            let mut added = false;
            for &(skey, raw) in &arm_keys {
                if seen.contains_key(&raw) {
                    continue;
                }
                seen.insert(raw, has_inner);
                raw_entries.push((skey, raw, arm_idx));
                added = true;
            }
            if added {
                raw_arms.push((arm, pat, has_inner));
            }
            run_len += 1;
        }

        if raw_entries.len() < BSEARCH_MIN_KEYS {
            return Ok(None);
        }
        let arm_blks: Vec<BSearchArm> = raw_arms
            .into_iter()
            .map(|(arm, pat, has_inner)| BSearchArm { arm, pat, blk: self.b.new_block(), has_inner })
            .collect();
        let mut entries: Vec<(i64, u64, Block)> =
            raw_entries.into_iter().map(|(skey, raw, idx)| (skey, raw, arm_blks[idx].blk)).collect();
        match mode {
            BSearchMode::Int { signed: true, .. } => entries.sort_unstable_by_key(|e| e.0),
            _ => entries.sort_unstable_by_key(|e| e.1),
        }
        Ok(Some(BSearchRun { mode, run_len, arm_blks, entries }))
    }

    fn extract_int_keys(&self, pat: u32, ir_ty: u8, signed: bool, out: &mut Vec<(i64, u64)>) -> bool {
        use concorde_check::ast::lit;
        if self.tb.padj.get(&pat).copied().unwrap_or(0) != 0 {
            return false;
        }
        match self.nk(pat) {
            k::PAT_PAREN => self.extract_int_keys(self.kids(pat)[0], ir_ty, signed, out),
            k::PAT_LIT => {
                if !matches!(self.tb.body.lit[pat as usize], lit::INT | lit::CHAR | lit::BYTE) {
                    return false;
                }
                let raw = self.tb.body.litval[pat as usize];
                if signed {
                    let s = match ir_ty {
                        TY_I8 => raw as i8 as i64,
                        TY_I16 => raw as i16 as i64,
                        TY_I32 => raw as i32 as i64,
                        _ => raw as i64,
                    };
                    out.push((s, s as u64));
                } else {
                    let u = match ir_ty {
                        TY_I8 => raw & 0xFF,
                        TY_I16 => raw & 0xFFFF,
                        TY_I32 => raw & 0xFFFF_FFFF,
                        _ => raw,
                    };
                    out.push((0, u));
                }
                true
            }
            k::PAT_OR => {
                if self.pat_binds(pat) {
                    return false;
                }
                let kids = self.kids(pat);
                if kids.is_empty() {
                    return false;
                }
                kids.into_iter().all(|c| self.extract_int_keys(c, ir_ty, signed, out))
            }
            _ => false,
        }
    }

    /// Extracts `(0, variant_index)` keys for an enum arm; returns `Some(has_inner)` or `None` if ineligible.
    fn extract_enum_keys(&self, pat: u32, peel_ref: bool, out: &mut Vec<(i64, u64)>) -> Option<bool> {
        let want_adj = if peel_ref { 1u32 } else { 0u32 };
        let check_adj = |node: u32| -> bool {
            self.tb.padj.get(&node).copied().unwrap_or(0) == want_adj
                && self.tb.pderef.get(&node).copied().unwrap_or(0) == 0
        };
        match self.nk(pat) {
            k::PAT_PATH => {
                if !check_adj(pat) {
                    return None;
                }
                let d = self.pat_def(pat)?;
                if self.cx.w.kind(d) != dk::VARIANT {
                    return None;
                }
                out.push((0, self.cx.variant_of_def(d) as u64));
                Some(false)
            }
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] == 0 || !check_adj(pat) {
                    return None;
                }
                let d = self.pat_def(pat)?;
                if self.cx.w.kind(d) != dk::VARIANT {
                    return None;
                }
                out.push((0, self.cx.variant_of_def(d) as u64));
                Some(false)
            }
            k::PAT_TUPLE_STRUCT | k::PAT_STRUCT => {
                if !check_adj(pat) {
                    return None;
                }
                let d = self.pat_def(pat)?;
                if self.cx.w.kind(d) != dk::VARIANT {
                    return None;
                }
                out.push((0, self.cx.variant_of_def(d) as u64));
                Some(true)
            }
            k::PAT_OR => {
                if self.tb.padj.get(&pat).copied().unwrap_or(0) != 0 || self.pat_binds(pat) {
                    return None;
                }
                let kids = self.kids(pat);
                if kids.is_empty() {
                    return None;
                }
                for c in kids {
                    let mut sub = c;
                    while self.nk(sub) == k::PAT_PAREN {
                        if self.tb.padj.get(&sub).copied().unwrap_or(0) != 0 {
                            return None;
                        }
                        sub = self.kids(sub)[0];
                    }
                    if self.extract_enum_keys(sub, peel_ref, out)? {
                        return None;
                    }
                }
                Some(false)
            }
            _ => None,
        }
    }

    /// Emits a balanced 3-way binary-search decision tree (`< mid` -> left, `== mid` -> arm, `> mid` -> fallthrough
    /// right) over strictly sorted `entries`, jumping to `default_blk` on miss.
    fn emit_bsearch_tree(&mut self, val: Slot, ir_ty: u8, signed: bool, entries: &[(i64, u64, Block)], default_blk: Block) {
        match entries {
            [] => self.goto(default_blk),
            &[(_, raw, target)] => {
                let c = self.konst(ir_ty, raw);
                self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c, target);
                self.goto(default_blk);
            }
            &[(_, r0, t0), (_, r1, t1)] => {
                let c0 = self.konst(ir_ty, r0);
                self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c0, t0);
                let c1 = self.konst(ir_ty, r1);
                self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c1, t1);
                self.goto(default_blk);
            }
            _ => {
                let mid = entries.len() / 2;
                let (_, raw_mid, target_mid) = entries[mid];
                let left_blk = self.b.new_block();
                let c_mid = self.konst(ir_ty, raw_mid);
                let lt = if signed { OP_JMP_SLT } else { OP_JMP_ULT };
                self.b.jmp_cmp(lt, ir_ty, val, c_mid, left_blk);
                self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c_mid, target_mid);
                self.emit_bsearch_tree(val, ir_ty, signed, &entries[mid + 1..], default_blk);
                self.b.place(left_blk);
                self.emit_bsearch_tree(val, ir_ty, signed, &entries[..mid], default_blk);
            }
        }
    }

    /// Lowers one arm reached from `emit_bsearch_tree`: skips redundant `test_pat` when `!has_inner`, otherwise tests
    /// inner sub-patterns with `fail = after_run`, then binds and lowers the arm body identically to `match_arm`.
    #[allow(clippy::too_many_arguments)]
    fn match_arm_bsearch(
        &mut self,
        arm: u32,
        pat: u32,
        pl: crate::fx::Pl,
        sty: u32,
        origin: Option<crate::pat::Origin>,
        dst: Option<crate::fx::Pl>,
        end: Block,
        after_run: Block,
        has_inner: bool,
    ) -> R<()> {
        let ak = self.kids(arm);
        let body = *ak.last().unwrap();
        if has_inner {
            self.test_pat(pat, pl, sty, after_run)?;
        }
        if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
            self.forget_variants(*v, path, pat, sty);
        }
        self.push_scope();
        self.bind_pat(pat, pl, sty, origin)?;
        let mark = self.temps.len();
        self.term_into(body, dst)?;
        self.flush_temps(mark)?;
        self.pop_scope()?;
        self.goto(end);
        Ok(())
    }

    /// Arm `arm` of a match with pattern `pat` (the arm's, or one alternative of it): its test, guard, bindings and
    /// body (into `dst`, then to `end`); to the next candidate when it does not apply.
    #[allow(clippy::too_many_arguments)]
    fn match_arm(
        &mut self,
        arm: u32,
        pat: u32,
        pl: crate::fx::Pl,
        sty: u32,
        origin: Option<crate::pat::Origin>,
        dst: Option<crate::fx::Pl>,
        end: Block,
    ) -> R<()> {
        let ak = self.kids(arm);
        let body = *ak.last().unwrap();
        {
            let next = self.b.new_block();
            let guarded = self.fl(arm) & k::F_HAS_GUARD != 0;
            // A guard that fails for one alternative of an or-pattern tries the next one (rustc's candidates, the
            // last or-pattern's alternatives first): the arm is tested with each combination of alternatives in turn.
            let retry = if guarded { self.or_retry(pat) } else { None };
            let fail = match &retry {
                Some((_, _, advance)) => *advance,
                None => next,
            };
            self.test_pat(pat, pl, sty, fail)?;
            if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
                self.forget_variants(*v, path, pat, sty);
            }
            self.push_scope();
            let g0 = self.scopes.last().unwrap().len();
            if guarded {
                self.guard(pat, pl, sty, ak[1], fail)?;
            }
            let c0 = self.scopes.last().unwrap().len();
            let r = self.bind_pat(pat, pl, sty, origin.clone());
            self.guard_refs.clear();
            r?;
            // The arm's bindings come before what an `if let` guard bound and kept (dropped after them).
            if c0 > g0 {
                let s = self.scopes.last_mut().unwrap();
                let arm: Vec<_> = s.drain(c0..).collect();
                s.splice(g0..g0, arm);
            }
            // An arm is a terminating scope: the temporaries of an arm that is an expression (not a block) are
            // dropped at its end, before its bindings.
            let mark = self.temps.len();
            self.term_into(body, dst)?;
            self.flush_temps(mark)?;
            self.pop_scope()?;
            self.goto(end);
            if let Some((ors, top, advance)) = retry {
                // The next combination: the last or-pattern's alternative first, wrapping into the one before it.
                self.b.place(advance);
                for &(or, s, n) in ors.iter().rev() {
                    self.or_force.remove(&or);
                    let one = self.konst(TY_I64, 1);
                    self.b.bin(OP_ADD, TY_I64, s, s, one);
                    let nv = self.konst(TY_I64, n);
                    self.b.jmp_cmp(OP_JMP_ULT, TY_I64, s, nv, top);
                    let z = self.konst(TY_I64, 0);
                    self.b.copy(TY_I64, s, z);
                }
                self.goto(next);
            }
            self.b.place(next);
        }
        Ok(())
    }

    /// For a guarded arm whose pattern holds or-patterns, none inside another, with at most 64 combinations of
    /// alternatives: each or-pattern's slot of the alternative to test (`Fx::or_force`, zeroed here), the block that
    /// tests the arm again (entered now) and the block that moves to the next combination (`match_expr`).
    #[allow(clippy::type_complexity)]
    fn or_retry(&mut self, pat: u32) -> Option<(Vec<(u32, Slot, u64)>, Block, Block)> {
        let mut ors = vec![];
        let mut stack = vec![(pat, false)];
        let mut combos = 1u64;
        while let Some((p, inside_or)) = stack.pop() {
            let or = self.nk(p) == k::PAT_OR;
            if or {
                if inside_or {
                    return None;
                }
                let n = self.kids(p).len() as u64;
                combos = combos.saturating_mul(n);
                ors.push((p, n));
            }
            for c in self.kids(p).into_iter().rev() {
                stack.push((c, inside_or || or));
            }
        }
        if ors.is_empty() || combos > 64 {
            return None;
        }
        let mut out = vec![];
        for (or, n) in ors {
            let s = self.b.slot(TY_I64);
            self.b.konst(TY_I64, s, 0);
            self.or_force.insert(or, s);
            out.push((or, s, n));
        }
        let (top, advance) = (self.b.new_block(), self.b.new_block());
        self.goto(top);
        self.b.place(top);
        Some((out, top, advance))
    }

    /// A match arm's guard `g` (to `next` when false). As in rustc, the arm's by-value bindings name the matched place
    /// while it runs (`guard_bind`: nothing is moved before the guard succeeds), and it is a terminating scope: its
    /// temporaries are dropped on both outcomes. An `if let` guard's bindings and scrutinee temporaries live to the end
    /// of the arm when it succeeds (in the arm's scope, before its bindings), and are dropped when it fails.
    fn guard(&mut self, pat: u32, pl: crate::fx::Pl, ty: u32, g: u32, next: Block) -> R<()> {
        self.guard_bind = true;
        let r = self.bind_pat(pat, pl, ty, None);
        self.guard_bind = false;
        r?;
        let mark = self.temps.len();
        let g0 = self.scopes.last().unwrap().len();
        let (ok, no) = (self.b.new_block(), self.b.new_block());
        let ext = std::mem::replace(&mut self.extending, false);
        let r = self.cond_jump(g, ok, no);
        self.extending = ext;
        r?;
        let ents = self.temps[mark..].to_vec();
        self.temps.truncate(mark);
        for root in std::mem::take(&mut self.guard_aliased) {
            self.locals.remove(&root);
        }
        let mut bound: Vec<_> = self.scopes.last().unwrap()[g0..].iter().chain(&ents).copied().collect();
        bound.sort_by_key(|e| e.seq);
        self.b.place(no);
        self.drop_ents(&bound)?;
        self.goto(next);
        self.b.place(ok);
        if self.has_let(g) {
            // Each `let` of a chain is a scope of its own: its bindings, then its scrutinee's temporaries, the last
            // `let`'s first (creation order, newest first), as in an `if let` chain.
            let s = self.scopes.last_mut().unwrap();
            let mut kept: Vec<_> = s.drain(g0..).chain(ents).collect();
            kept.sort_by_key(|e| e.seq);
            s.extend(kept);
            Ok(())
        } else {
            self.drop_ents(&ents)
        }
    }

    /// `for pat in iter { body }`: a counter loop for integer ranges, `IntoIterator` / `Iterator::next` otherwise.
    /// rustc's desugaring is `{ let result = match into_iter(head) { mut iter => loop { .. } }; result }`: the head's
    /// temporaries are dropped when the loop ends, by that `let`, also when the loop is a block's tail before edition
    /// 2024 (not after the block's locals, as a tail's are).
    #[allow(clippy::too_many_arguments)]
    pub fn for_loop(
        &mut self,
        n: u32,
        label: u32,
        kids: &[u32],
        done: Block,
        head: Block,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let mark = self.temps.len();
        let ext = std::mem::replace(&mut self.extending, false);
        let r = self.for_loop_in(n, label, kids, done, head, dst, tl);
        self.extending = ext;
        let v = r?;
        self.flush_temps(mark)?;
        Ok(v)
    }

    #[allow(clippy::too_many_arguments)]
    fn for_loop_in(
        &mut self,
        n: u32,
        label: u32,
        kids: &[u32],
        done: Block,
        head: Block,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let (pat, iter, body) = (kids[0], kids[1], kids[2]);
        let depth = self.scopes.len();
        let mut inner = iter;
        while self.nk(inner) == k::E_PAREN {
            inner = self.kids(inner)[0];
        }
        if self.nk(inner) == k::E_RANGE
            && self.fl(inner) & (k::F_RANGE_LO | k::F_RANGE_HI) == (k::F_RANGE_LO | k::F_RANGE_HI)
        {
            let ik = self.kids(inner);
            let et = self.ety(ik[0])?;
            if let Some((ir, signed)) = self.cx.tint(et)
                && ir != TY_I128
                && self.cx.tkind(et) != tk::CHAR
                && !self.tb.adj.contains_key(&iter)
            {
                let incl = self.fl(inner) & k::F_RANGE_INCL != 0;
                return self.for_range(
                    n,
                    label,
                    (pat, incl),
                    (ik[0], ik[1]),
                    body,
                    (et, ir, signed),
                    (done, head),
                    depth,
                    dst,
                    tl,
                );
            }
        }
        let (iv, it) = self.expr_t(iter)?;
        let lang = self.cx.sess.lang.clone();
        let into_iter = self.cx.trait_fn(lang.into_iterator, "into_iter")?;
        let alias = self.cx.tcx().alias(lang.into_iter_into_iter, &[it]);
        let iter_ty = self.cx.norm(alias)?;
        let ivv = self.call_def(into_iter, vec![it], vec![(iv, it)], iter_ty)?;
        let itl = self.tl(iter_ty)?;
        let ip = self.v_place(ivv, &itl);
        // rustc's desugaring: `match into_iter(head) { mut iter => loop { match next(&mut iter) { None => break,
        // Some(pat) => body }; } }`. The iterator is a binding of the outer match, dropped after the loop however it
        // ends (a `return` or `?` in the body drops it too); `next`'s result is a temporary of the inner match's
        // statement, dropped at the end of each iteration (an item bound to `_` is dropped there).
        self.push_scope();
        if self.cx.needs_drop(iter_ty) {
            let flag = self.flag_slot();
            let on = self.konst(TY_I8, 1);
            self.b.copy(TY_I8, flag, on);
            let e = self.new_ent(ip, iter_ty, flag);
            self.scopes.last_mut().unwrap().push(e);
        }
        let next = self.cx.trait_fn(lang.iterator, "next")?;
        let ialias = self.cx.tcx().alias(lang.iter_item, &[iter_ty]);
        let item_ty = self.cx.norm(ialias)?;
        let opt_ty = self.cx.tcx().adt(lang.option, &[item_ty]);
        let mref = self.cx.tcx().mk(tk::REF_MUT, iter_ty, 0);
        let l = self.loop_cx(label, done, Some(head), None, depth + 1, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        let ia = self.addr(ip);
        let ov = self.call_def(next, vec![iter_ty], vec![(V::Sc(ia, TY_PTR), mref)], opt_ty)?;
        let otl = self.tl(opt_ty)?;
        let op = self.v_place(ov, &otl);
        let origin = if self.cx.needs_drop(opt_ty) {
            self.reg_temp(op, opt_ty);
            Some(crate::pat::Origin::Temp(self.reg_temp_flag, opt_ty, Some(vec![crate::moves::VAR_STEP | 1, 0])))
        } else {
            None
        };
        let vi = self.variant_index(op, opt_ty)?;
        let one = self.konst(TY_I64, 1);
        self.b.jmp_cmp(OP_JMP_NE, TY_I64, vi, one, done);
        let payload = self.field_pl(op, opt_ty, 1, 0)?;
        self.push_scope();
        let fail = self.b.new_block();
        self.test_pat(pat, payload, item_ty, fail)?;
        self.bind_pat(pat, payload, item_ty, origin)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(head);
        self.b.place(fail);
        self.b.trap();
        self.b.block();
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        // The iterator is dropped after the loop.
        self.pop_scope()?;
        Ok(self.finish_result(dst, &tl))
    }

    #[allow(clippy::too_many_arguments)]
    fn for_range(
        &mut self,
        n: u32,
        label: u32,
        (pat, incl): (u32, bool),
        (lo, hi): (u32, u32),
        body: u32,
        (et, ir, signed): (u32, u8, bool),
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let (lv, _) = self.expr_t(lo)?;
        let (hv, _) = self.expr_t(hi)?;
        let (ls, hs) = (self.sc(lv, ir)?, self.sc(hv, ir)?);
        let i = self.b.slot(ir);
        self.b.copy(ir, i, ls);
        let hi_s = self.b.slot(ir);
        self.b.copy(ir, hi_s, hs);
        let cont = self.b.new_block();
        let l = self.loop_cx(label, done, Some(cont), None, depth, n);
        self.loops.push(l);
        let ipl = self.obj(crate::place::tsize(ir), crate::place::tsize(ir));
        let (lt, le) = if signed { (OP_JMP_SLT, OP_JMP_SLE) } else { (OP_JMP_ULT, OP_JMP_ULE) };
        let body_blk = self.b.new_block();
        self.enter(head);
        // Continue while `i < hi` (or `i <= hi`).
        self.b.jmp_cmp(if incl { le } else { lt }, ir, i, hi_s, body_blk);
        self.goto(done);
        self.b.place(body_blk);
        self.st(ipl, ir, i);
        self.push_scope();
        let fail = self.b.new_block();
        self.test_pat(pat, ipl, et, fail)?;
        self.bind_pat(pat, ipl, et, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.goto(cont);
        self.b.place(fail);
        self.b.trap();
        self.b.block();
        self.b.place(cont);
        if incl {
            // Stop after the last value (no wrap-around at the type's maximum).
            self.b.jmp_cmp(OP_JMP_EQ, ir, i, hi_s, done);
        }
        self.b.imm(OP_ADDI, ir, i, i, 1);
        self.goto(head);
        self.loops.pop();
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }
}

#[cfg(test)]
mod tests {
    use super::bsearch_partition_order;

    #[test]
    fn bsearch_partition_covers_all_keys_in_balanced_log_order() {
        let keys: Vec<u64> = (0..15).collect();
        let order = bsearch_partition_order(&keys);
        assert_eq!(order[0], 7, "15-key root split must test midpoint 7 first");
        assert_eq!(order.len(), keys.len());
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, keys, "partition must visit every key exactly once");
    }
}
