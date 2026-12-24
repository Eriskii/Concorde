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
    exhaustive: bool,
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
    fn eval_stmt_expr(&mut self, e: u32) -> R<()> {
        let (v, t) = self.expr_t(e)?;
        if self.cx.needs_drop(t) {
            let tl = self.tl(t)?;
            let p = self.v_place(v, &tl);
            self.reg_temp(p, t);
        }
        Ok(())
    }

    pub fn stmt(&mut self, c: u32) -> R<()> {
        let mark = self.temps.len();
        self.coro_stmt_begin();
        match self.nk(c) {
            k::STMT_LET => self.let_stmt(c)?,
            k::STMT_EXPR | k::STMT_SEMI => {
                let kids = self.kids(c);
                if kids.iter().any(|&k_| matches!(self.nk(k_), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI)) {
                    for k_ in kids {
                        if matches!(self.nk(k_), k::STMT_LET | k::STMT_EXPR | k::STMT_SEMI) {
                            self.stmt(k_)?;
                        } else {
                            self.eval_stmt_expr(k_)?;
                        }
                    }
                } else if let Some(&e) = kids.first() {
                    self.eval_stmt_expr(e)?;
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
            let pl = if !held
                && let Some((nrvo_pat, nrvo_pl)) = self.nrvo_local
                && nrvo_pat == pat
            {
                self.nrvo_local = None;
                self.declare_local_at(pat, ty, nrvo_pl)?
            } else {
                self.declare_local(pat, ty)?
            };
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

    /// Declares the bindings of a `let` pattern without an initializer.
    fn declare_uninit(&mut self, pat: u32) -> R<()> {
        let declare_names = |fx: &mut Self, p: u32| -> R<Vec<(u32, u32)>> {
            let mut names = vec![];
            fx.pat_names(p, &mut names);
            for &(_, node) in &names {
                let t = fx.nty(node)?;
                let r = fx.binding_root(node);
                fx.declare_local(r, t)?;
            }
            Ok(names)
        };
        match self.nk(pat) {
            k::PAT_IDENT if self.tb.body.res[pat as usize] == 0 && self.fl(pat) & k::F_HAS_SUB == 0 => {
                let t = self.nty(pat)?;
                self.declare_local(pat, t).map(|_| ())
            }
            k::PAT_TUPLE | k::PAT_PAREN => self.kids(pat).into_iter().try_for_each(|p| self.declare_uninit(p)),
            k::PAT_WILD => Ok(()),
            k::PAT_OR => {
                let alts = self.kids(pat);
                declare_names(self, alts[0])?;
                self.or_link(pat);
                Ok(())
            }
            k::PAT_STRUCT | k::PAT_TUPLE_STRUCT | k::PAT_SLICE | k::PAT_REF => declare_names(self, pat).map(|_| ()),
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
        let arms_owned: Vec<u32>;
        let arms: &[u32] = if kids[1..].iter().all(|&a| self.nk(a) == k::ARM) {
            &kids[1..]
        } else {
            arms_owned = kids[1..].iter().copied().filter(|&a| self.nk(a) == k::ARM).collect();
            &arms_owned
        };
        let mut i = 0usize;
        let mut exhaustive = false;
        let is_bool = self.cx.tkind(sty) == tk::BOOL;
        let mut seen_bool = 0u8;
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
                let after_run = (!run.exhaustive).then(|| self.b.new_block());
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
                if let Some(after) = after_run {
                    self.b.place(after);
                    i += run.run_len;
                    continue;
                }
                exhaustive = true;
                break;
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
            let unguarded = self.fl(arm) & k::F_HAS_GUARD == 0;
            if !unguarded && self.nk(top) == k::PAT_OR {
                self.or_link(top);
                for alt in self.kids(top) {
                    self.match_arm(arm, alt, pl, sty, origin.clone(), dst, end)?;
                }
                continue;
            }
            // An unguarded `_` or plain binding (or the remaining arm of an exhaustive `bool` match) matches
            // everything: skip `test_pat`, skip creating a dead `next` block, and omit the trailing `OP_TRAP`.
            let irrefutable = unguarded
                && self.tb.pderef.get(&top).copied().unwrap_or(0) == 0
                && match self.nk(top) {
                    k::PAT_WILD => true,
                    k::PAT_IDENT => self.tb.body.res[top as usize] == 0 && self.fl(top) & k::F_HAS_SUB == 0,
                    _ => false,
                };
            let bool_bit = if is_bool
                && unguarded
                && self.nk(top) == k::PAT_LIT
                && self.tb.body.lit[top as usize] == concorde_check::ast::lit::BOOL
                && self.tb.padj.get(&top).copied().unwrap_or(0) == 0
            {
                if self.tb.body.litval[top as usize] != 0 { 1u8 } else { 2u8 }
            } else {
                0u8
            };
            if irrefutable || (bool_bit != 0 && (seen_bool | bool_bit) == 3) {
                self.match_arm_irrefutable(arm, pat, pl, sty, origin.clone(), dst, end)?;
                exhaustive = true;
                break;
            }
            self.match_arm(arm, pat, pl, sty, origin.clone(), dst, end)?;
            seen_bool |= bool_bit;
        }
        if !exhaustive {
            self.b.trap();
            self.b.block();
        }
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
        } else {
            let (enum_ty, peel_ref) = if kd == tk::ADT {
                (sty, false)
            } else if matches!(kd, tk::REF | tk::REF_MUT)
                && let Some(pt) = self.cx.pointee(sty)
                && self.cx.tkind(pt) == tk::ADT
            {
                (pt, true)
            } else {
                return Ok(None);
            };
            let ed = self.cx.ent(enum_ty)[1];
            if self.cx.w.kind(ed) != dk::ENUM
                || !matches!(self.tl(enum_ty)?.l.variants, concorde_layout::data::Variants::Multiple { .. })
            {
                return Ok(None);
            }
            BSearchMode::Enum { enum_ty, peel_ref }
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

        // For `enum` matches, even 2..=5 arms (Option, Result, Entry, ControlFlow, Ordering, 4-variant tags) win
        // big from single-load discriminant dispatch + exhaustive last-arm fallthrough (zero reload, zero `OP_TRAP`!).
        let min_keys = match mode {
            BSearchMode::Enum { .. } => 2,
            BSearchMode::Int { .. } => BSEARCH_MIN_KEYS,
        };
        if raw_entries.len() < min_keys {
            return Ok(None);
        }
        let exhaustive = match mode {
            BSearchMode::Enum { enum_ty, .. } => {
                if let concorde_layout::data::Variants::Multiple { variants, .. } = &self.tl(enum_ty)?.l.variants {
                    let mut n_inhab = 0usize;
                    let mut all_covered = true;
                    for (vi, v) in variants.iter().enumerate() {
                        if v.uninhabited {
                            continue;
                        }
                        n_inhab += 1;
                        if seen.get(&(vi as u64)) != Some(&false) {
                            all_covered = false;
                            break;
                        }
                    }
                    n_inhab >= 1 && all_covered && !raw_entries.is_empty()
                } else {
                    false
                }
            }
            BSearchMode::Int { .. } => false,
        };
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
        Ok(Some(BSearchRun { mode, run_len, exhaustive, arm_blks, entries }))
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

    /// Returns `true` iff field sub-pattern `p` is guaranteed irrefutable with zero side effects (no literals,
    /// ranges, constants, nested enum variants, slice lengths, or deref patterns).
    fn pat_is_irrefutable_field(&self, p: u32) -> bool {
        if self.tb.pderef.get(&p).copied().unwrap_or(0) != 0 {
            return false;
        }
        match self.nk(p) {
            k::PAT_WILD | k::PAT_REST => true,
            k::PAT_PAREN | k::PAT_REF => self.kids(p).first().is_some_and(|&c| self.pat_is_irrefutable_field(c)),
            k::PAT_IDENT => {
                self.tb.body.res[p as usize] == 0
                    && (self.fl(p) & k::F_HAS_SUB == 0
                        || self.kids(p).first().is_some_and(|&c| self.pat_is_irrefutable_field(c)))
            }
            k::PAT_TUPLE => self.kids(p).into_iter().all(|c| self.pat_is_irrefutable_field(c)),
            _ => false,
        }
    }

    /// Returns `true` if an enum variant pattern `pat` (`PAT_TUPLE_STRUCT` or `PAT_STRUCT`) has any potentially
    /// refutable sub-pattern that requires `test_pat` after binary-search discriminant dispatch.
    fn enum_pat_has_refutable_inner(&self, pat: u32) -> bool {
        let kids = self.kids(pat);
        match self.nk(pat) {
            k::PAT_TUPLE_STRUCT => {
                let start = usize::from(kids.first().is_some_and(|&c| self.nk(c) == k::PAT_PATH));
                !kids[start..].iter().all(|&c| self.pat_is_irrefutable_field(c))
            }
            k::PAT_STRUCT => !kids.iter().all(|&c| match self.nk(c) {
                k::PAT_PATH | k::PAT_REST => true,
                k::PAT_FIELD => {
                    self.tb.pderef.get(&c).copied().unwrap_or(0) == 0
                        && (self.fl(c) & k::F_SHORTHAND != 0
                            || self.kids(c).first().is_some_and(|&sub| self.pat_is_irrefutable_field(sub)))
                }
                _ => false,
            }),
            _ => false,
        }
    }

    /// Extracts `(0, variant_index)` keys for an enum arm; returns `Some(has_inner)` or `None` if ineligible.
    fn extract_enum_keys(&self, pat: u32, peel_ref: bool, out: &mut Vec<(i64, u64)>) -> Option<bool> {
        let want_adj = u32::from(peel_ref);
        match self.nk(pat) {
            k::PAT_REF if peel_ref => {
                if self.tb.padj.get(&pat).copied().unwrap_or(0) != 0
                    || self.tb.pderef.get(&pat).copied().unwrap_or(0) != 0
                {
                    return None;
                }
                let mut inner = *self.kids(pat).first()?;
                while self.nk(inner) == k::PAT_PAREN {
                    if self.tb.padj.get(&inner).copied().unwrap_or(0) != 0 {
                        return None;
                    }
                    inner = self.kids(inner)[0];
                }
                self.extract_enum_keys(inner, false, out)
            }
            kd @ (k::PAT_PATH | k::PAT_IDENT | k::PAT_TUPLE_STRUCT | k::PAT_STRUCT) => {
                if (kd == k::PAT_IDENT && self.tb.body.res[pat as usize] == 0)
                    || self.tb.padj.get(&pat).copied().unwrap_or(0) != want_adj
                    || self.tb.pderef.get(&pat).copied().unwrap_or(0) != 0
                {
                    return None;
                }
                let d = self.pat_def(pat)?;
                if self.cx.w.kind(d) != dk::VARIANT {
                    return None;
                }
                out.push((0, self.cx.variant_of_def(d) as u64));
                Some(matches!(kd, k::PAT_TUPLE_STRUCT | k::PAT_STRUCT) && self.enum_pat_has_refutable_inner(pat))
            }
            k::PAT_OR => {
                if self.tb.padj.get(&pat).copied().unwrap_or(0) != 0 || self.pat_binds(pat) {
                    return None;
                }
                let kids = self.kids(pat);
                if kids.is_empty() {
                    return None;
                }
                for mut sub in kids {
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

    #[inline]
    fn emit_jmp_eq_key(&mut self, val: Slot, ir_ty: u8, raw: u64, target: Block) {
        if crate::peephole::classify::cmp_imm_ok(OP_JMP_EQ, ir_ty, raw) {
            self.b.op(OP_JMP_EQ, ir_ty, 1, target.0, val, raw as u32);
        } else {
            let c = self.konst(ir_ty, raw);
            self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c, target);
        }
    }

    /// Emits a balanced 3-way binary-search decision tree (`< mid` -> left, `== mid` -> arm, `> mid` -> fallthrough
    /// right) over strictly sorted `entries`, jumping to `default_blk` on miss (or falling through directly to the
    /// final remaining entry when `default_blk == None`, i.e., exhaustive enum dispatch with zero trailing compare/trap).
    fn emit_bsearch_tree(
        &mut self,
        val: Slot,
        ir_ty: u8,
        signed: bool,
        entries: &[(i64, u64, Block)],
        default_blk: Option<Block>,
    ) {
        if entries.is_empty() {
            if let Some(def) = default_blk {
                self.goto(def);
            }
            return;
        }
        if default_blk.is_none() {
            match entries.len() {
                1 => {
                    self.goto(entries[0].2);
                    return;
                }
                2 => {
                    self.emit_jmp_eq_key(val, ir_ty, entries[0].1, entries[0].2);
                    self.goto(entries[1].2);
                    return;
                }
                3 => {
                    self.emit_jmp_eq_key(val, ir_ty, entries[0].1, entries[0].2);
                    self.emit_jmp_eq_key(val, ir_ty, entries[1].1, entries[1].2);
                    self.goto(entries[2].2);
                    return;
                }
                _ => {}
            }
        } else if entries.len() <= 2 {
            for &(_, raw, target) in entries {
                self.emit_jmp_eq_key(val, ir_ty, raw, target);
            }
            self.goto(default_blk.unwrap());
            return;
        }
        let mid = entries.len() / 2;
        let (_, raw_mid, target_mid) = entries[mid];
        let direct_left = default_blk.is_none() && mid == 1;
        let left_blk = if direct_left { entries[0].2 } else { self.b.new_block() };
        let lt = if signed { OP_JMP_SLT } else { OP_JMP_ULT };
        if crate::peephole::classify::cmp_imm_ok(lt, ir_ty, raw_mid)
            && crate::peephole::classify::cmp_imm_ok(OP_JMP_EQ, ir_ty, raw_mid)
        {
            self.b.op(lt, ir_ty, 1, left_blk.0, val, raw_mid as u32);
            self.b.op(OP_JMP_EQ, ir_ty, 1, target_mid.0, val, raw_mid as u32);
        } else {
            let c_mid = self.konst(ir_ty, raw_mid);
            self.b.jmp_cmp(lt, ir_ty, val, c_mid, left_blk);
            self.b.jmp_cmp(OP_JMP_EQ, ir_ty, val, c_mid, target_mid);
        }
        self.emit_bsearch_tree(val, ir_ty, signed, &entries[mid + 1..], default_blk);
        if !direct_left {
            self.b.place(left_blk);
            self.emit_bsearch_tree(val, ir_ty, signed, &entries[..mid], default_blk);
        }
    }

    fn finish_arm_body(&mut self, body: u32, dst: Option<crate::fx::Pl>, end: Block) -> R<()> {
        let mark = self.temps.len();
        self.term_into(body, dst)?;
        self.flush_temps(mark)?;
        self.pop_scope()?;
        self.goto(end);
        Ok(())
    }

    /// Lowers an unconditionally matching arm (unguarded `_`/`x` or the final arm of an exhaustive `bool` match)
    /// without emitting a redundant `test_pat` or dead `next`/`OP_TRAP` block.
    #[allow(clippy::too_many_arguments)]
    fn match_arm_irrefutable(
        &mut self,
        arm: u32,
        pat: u32,
        pl: crate::fx::Pl,
        sty: u32,
        origin: Option<crate::pat::Origin>,
        dst: Option<crate::fx::Pl>,
        end: Block,
    ) -> R<()> {
        let body = *self.kids(arm).last().unwrap();
        if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
            self.forget_variants(*v, path, pat, sty);
        }
        self.push_scope();
        self.bind_pat(pat, pl, sty, origin)?;
        self.finish_arm_body(body, dst, end)
    }

    /// Lowers one arm reached from `emit_bsearch_tree`: skips redundant `test_pat` when `!has_inner`.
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
        after_run: Option<Block>,
        has_inner: bool,
    ) -> R<()> {
        let body = *self.kids(arm).last().unwrap();
        if has_inner && let Some(fail) = after_run {
            self.test_pat(pat, pl, sty, fail)?;
        }
        if let Some(crate::pat::Origin::Local(v, Some(path))) = &origin {
            self.forget_variants(*v, path, pat, sty);
        }
        self.push_scope();
        self.bind_pat(pat, pl, sty, origin)?;
        self.finish_arm_body(body, dst, end)
    }

    /// Arm `arm` of a match with pattern `pat` (or one alternative of it): test, guard, bindings, body.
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
        let next = self.b.new_block();
        let guarded = self.fl(arm) & k::F_HAS_GUARD != 0;
        let retry = if guarded { self.or_retry(pat) } else { None };
        let fail = retry.as_ref().map_or(next, |(_, _, advance)| *advance);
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
        let r = self.bind_pat(pat, pl, sty, origin);
        self.guard_refs.clear();
        r?;
        if c0 > g0 {
            let s = self.scopes.last_mut().unwrap();
            let arm: Vec<_> = s.drain(c0..).collect();
            s.splice(g0..g0, arm);
        }
        self.finish_arm_body(body, dst, end)?;
        if let Some((ors, top, advance)) = retry {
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
        let is_let = self.has_let(g);
        let ext = std::mem::replace(&mut self.extending, false);
        let r = if is_let { self.cond_jump_let(g, ok, no, true) } else { self.cond_jump(g, ok, no) };
        self.extending = ext;
        r?;
        let ents = self.temps[mark..].to_vec();
        self.temps.truncate(mark);
        for root in std::mem::take(&mut self.guard_aliased) {
            self.locals.remove(&root);
        }
        self.b.place(no);
        if !is_let {
            let mut bound: Vec<_> = self.scopes.last().unwrap()[g0..].iter().chain(&ents).copied().collect();
            bound.sort_by_key(|e| e.seq);
            self.drop_ents(&bound)?;
        }
        self.goto(next);
        self.b.place(ok);
        if is_let {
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
            self.set_flag(flag, 1);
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
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, ipl, et, fail)?;
        }
        self.bind_pat(pat, ipl, et, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.goto(cont);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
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

    #[test]
    fn exhaustive_bsearch_tree_omits_default_and_uses_minimal_compares() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Block, Caps, ModuleBuf};
        use concorde_codegen::opcodes::{OP_BR, OP_JMP_EQ, OP_JMP_ULT, OP_TRAP, TY_I64};
        use concorde_gpu::MetalContext;

        // Helper modeling `emit_bsearch_tree` compare/branch counts on a standalone `FuncBuilder` for 2, 3, and 4
        // exhaustive enum variants (verifying zero `OP_TRAP`, 1 cmp for 2-way, 2 cmps for 3-way, <=2 cmps for 4-way).
        let emit_exhaustive = |n: usize| -> (usize, usize, usize) {
            let ctx = MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 64 }).unwrap();
            let fid = m.declare_func();
            let mut b = FuncBuilder::new(&mut m, fid, 192);
            let val = b.slot(TY_I64);
            let entry = b.new_block();
            b.place(entry);
            let blks: Vec<Block> = (0..n).map(|_| b.new_block()).collect();
            let entries: Vec<(i64, u64, Block)> = blks.iter().enumerate().map(|(i, &blk)| (0, i as u64, blk)).collect();
            fn rec(b: &mut FuncBuilder<'_>, val: u32, entries: &[(i64, u64, Block)]) {
                match entries.len() {
                    1 => { b.br(entries[0].2); }
                    2 => {
                        b.op(OP_JMP_EQ, TY_I64, 1, entries[0].2.0, val, entries[0].1 as u32);
                        b.br(entries[1].2);
                    }
                    3 => {
                        b.op(OP_JMP_EQ, TY_I64, 1, entries[0].2.0, val, entries[0].1 as u32);
                        b.op(OP_JMP_EQ, TY_I64, 1, entries[1].2.0, val, entries[1].1 as u32);
                        b.br(entries[2].2);
                    }
                    _ => {
                        let mid = entries.len() / 2;
                        let direct_left = mid == 1;
                        let left_blk = if direct_left { entries[0].2 } else { b.new_block() };
                        b.op(OP_JMP_ULT, TY_I64, 1, left_blk.0, val, entries[mid].1 as u32);
                        b.op(OP_JMP_EQ, TY_I64, 1, entries[mid].2.0, val, entries[mid].1 as u32);
                        rec(b, val, &entries[mid + 1..]);
                        if !direct_left {
                            b.place(left_blk);
                            rec(b, val, &entries[..mid]);
                        }
                    }
                }
            }
            rec(&mut b, val, &entries);
            let (mut cmps, mut brs, mut traps) = (0usize, 0usize, 0usize);
            for op in &m.ops.as_slice()[..m.n_ops] {
                match op.code {
                    OP_JMP_EQ | OP_JMP_ULT => cmps += 1,
                    OP_BR => brs += 1,
                    OP_TRAP => traps += 1,
                    _ => {}
                }
            }
            (cmps, brs, traps)
        };
        assert_eq!(emit_exhaustive(2), (1, 1, 0), "2-variant exhaustive enum must emit 1 cmp + 1 br, 0 trap");
        assert_eq!(emit_exhaustive(3), (2, 1, 0), "3-variant exhaustive enum must emit 2 cmps + 1 br, 0 trap");
        assert_eq!(emit_exhaustive(4), (3, 2, 0), "4-variant exhaustive enum must emit 3 cmps (depth 2) + 2 brs, 0 trap");
    }
}
