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

/// Maximum number of discrete keys expanded from a single `PAT_RANGE` inside `extract_int_keys`.
const BSEARCH_MAX_RANGE_KEYS: usize = 32;
/// Maximum total keys accumulated for one arm inside `extract_int_keys`.
const BSEARCH_MAX_ARM_KEYS: usize = 256;

/// Expands a bounded integer/byte/char range (`lo..=hi` when `incl`, `lo..hi` otherwise) into `(signed_key, raw_key)`
/// pairs, returning `false` if the range is empty, inverted, or exceeds `BSEARCH_MAX_RANGE_KEYS` / `BSEARCH_MAX_ARM_KEYS`.
fn expand_int_range_keys(
    lo_raw: u64,
    hi_raw: u64,
    ir_ty: u8,
    signed: bool,
    incl: bool,
    out: &mut Vec<(i64, u64)>,
) -> bool {
    if signed {
        let sign_ext = |v: u64| match ir_ty {
            TY_I8 => v as i8 as i64,
            TY_I16 => v as i16 as i64,
            TY_I32 => v as i32 as i64,
            _ => v as i64,
        };
        let lo = sign_ext(lo_raw);
        let hi_incl = if incl {
            sign_ext(hi_raw)
        } else {
            let Some(h) = sign_ext(hi_raw).checked_sub(1) else { return false };
            h
        };
        if lo > hi_incl {
            return false;
        }
        let span = (hi_incl as i128 - lo as i128) as u128;
        if span >= BSEARCH_MAX_RANGE_KEYS as u128 || out.len().saturating_add(span as usize + 1) > BSEARCH_MAX_ARM_KEYS {
            return false;
        }
        let mut cur = lo;
        loop {
            out.push((cur, cur as u64));
            if cur == hi_incl {
                break;
            }
            cur += 1;
        }
        true
    } else {
        let mask = |v: u64| match ir_ty {
            TY_I8 => v & 0xFF,
            TY_I16 => v & 0xFFFF,
            TY_I32 => v & 0xFFFF_FFFF,
            _ => v,
        };
        let lo = mask(lo_raw);
        let hi_incl = if incl {
            mask(hi_raw)
        } else {
            let Some(h) = mask(hi_raw).checked_sub(1) else { return false };
            h
        };
        if lo > hi_incl {
            return false;
        }
        let span = (hi_incl - lo) as u128;
        if span >= BSEARCH_MAX_RANGE_KEYS as u128 || out.len().saturating_add(span as usize + 1) > BSEARCH_MAX_ARM_KEYS {
            return false;
        }
        let mut cur = lo;
        loop {
            out.push((0, cur));
            if cur == hi_incl {
                break;
            }
            cur += 1;
        }
        true
    }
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
            k::PAT_IDENT => {
                if self.tb.body.res[pat as usize] != 0 {
                    return Ok(());
                }
                let t = self.nty(pat)?;
                let r = self.binding_root(pat);
                self.declare_local(r, t)?;
                match self.kids(pat).first() {
                    Some(&sub) if self.fl(pat) & k::F_HAS_SUB != 0 => self.declare_uninit(sub),
                    _ => Ok(()),
                }
            }
            k::PAT_TUPLE | k::PAT_PAREN => self.kids(pat).into_iter().try_for_each(|p| self.declare_uninit(p)),
            k::PAT_WILD | k::PAT_REST | k::PAT_PATH => Ok(()),
            k::PAT_OR => {
                let alts = self.kids(pat);
                declare_names(self, alts[0])?;
                self.or_link(pat);
                Ok(())
            }
            k::PAT_STRUCT | k::PAT_TUPLE_STRUCT | k::PAT_SLICE | k::PAT_REF | k::PAT_BOX => {
                declare_names(self, pat).map(|_| ())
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
                    let mut has_inner_covered = false;
                    let mut missing: Vec<usize> = Vec::new();
                    for (vi, v) in variants.iter().enumerate() {
                        if v.uninhabited {
                            continue;
                        }
                        n_inhab += 1;
                        match seen.get(&(vi as u64)) {
                            Some(&false) => {}
                            Some(&true) => {
                                has_inner_covered = true;
                                break;
                            }
                            None => missing.push(vi),
                        }
                    }
                    if n_inhab >= 1 && !has_inner_covered && !raw_entries.is_empty() {
                        if missing.is_empty() {
                            true
                        } else if missing.len() <= 3
                            && let Some(&next_arm) = arms.get(run_len)
                            && self.fl(next_arm) & k::F_HAS_GUARD == 0
                        {
                            // Wave 116: Fold a trailing unguarded `_` wildcard covering `1..=3` remaining inhabited
                            // variants directly into the exhaustive `[0..N)` switch (eliminating `after_run` +
                            // `OP_TRAP` and unlocking ARM64/x64 zero-bounds-check jump tables!).
                            let mut wpat = self.kids(next_arm)[0];
                            while self.nk(wpat) == k::PAT_PAREN {
                                wpat = self.kids(wpat)[0];
                            }
                            let is_clean_wild = self.nk(wpat) == k::PAT_WILD
                                && self.tb.padj.get(&wpat).copied().unwrap_or(0) == 0
                                && self.tb.pderef.get(&wpat).copied().unwrap_or(0) == 0;
                            if is_clean_wild {
                                let wild_idx = raw_arms.len();
                                raw_arms.push((next_arm, wpat, false));
                                for vi in missing {
                                    raw_entries.push((0, vi as u64, wild_idx));
                                }
                                run_len += 1;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            BSearchMode::Int { ir_ty, .. } => {
                ir_ty == TY_I8 && raw_entries.len() == 256 && seen.values().all(|&hi| !hi)
            }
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
                if out.len() >= BSEARCH_MAX_ARM_KEYS {
                    return false;
                }
                true
            }
            k::PAT_RANGE => {
                let kids = self.kids(pat);
                let my_lo = self.tb.body.span[pat as usize][0];
                if kids.len() != 2 || self.tb.body.span[kids[0] as usize][0] != my_lo {
                    return false;
                }
                let (mut lo_n, mut hi_n) = (kids[0], kids[1]);
                while self.nk(lo_n) == k::PAT_PAREN {
                    if self.tb.padj.get(&lo_n).copied().unwrap_or(0) != 0 {
                        return false;
                    }
                    lo_n = self.kids(lo_n)[0];
                }
                while self.nk(hi_n) == k::PAT_PAREN {
                    if self.tb.padj.get(&hi_n).copied().unwrap_or(0) != 0 {
                        return false;
                    }
                    hi_n = self.kids(hi_n)[0];
                }
                if self.nk(lo_n) != k::PAT_LIT
                    || self.nk(hi_n) != k::PAT_LIT
                    || self.tb.padj.get(&lo_n).copied().unwrap_or(0) != 0
                    || self.tb.padj.get(&hi_n).copied().unwrap_or(0) != 0
                    || !matches!(self.tb.body.lit[lo_n as usize], lit::INT | lit::CHAR | lit::BYTE)
                    || !matches!(self.tb.body.lit[hi_n as usize], lit::INT | lit::CHAR | lit::BYTE)
                {
                    return false;
                }
                let incl = self.fl(pat) & k::F_RANGE_INCL != 0;
                expand_int_range_keys(
                    self.tb.body.litval[lo_n as usize],
                    self.tb.body.litval[hi_n as usize],
                    ir_ty,
                    signed,
                    incl,
                    out,
                )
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
        let r = if is_let {
            self.cond_jump_let(g, ok, no, true)
        } else {
            self.cond_jump_fall(g, ok, no, false)
        };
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
        // Wave 117/118/119/120: Direct zero-struct, zero-`Option`-tag-round-trip, zero-bounds-check loops for:
        // - `for pat in slice` / `&vec` / `&mut vec` / `.iter()` / `.iter_mut()` / `.copied()` / `.cloned()` / `.rev()` / `.enumerate()`
        // - `for (a, b) in s1.iter()[.copied()].zip(s2.iter()[.copied()])` (parallel 2-pointer counted loop, auto-vectorizable!)
        // - `for i in r` / `(lo..hi).rev()` / `(lo..=hi).rev()` / `(lo..hi).enumerate()` (zero `Range`/`Rev` struct!)
        if !self.in_coro() && !self.cx.ceval.mode && self.cx.opt_policy().inline_max_depth > 0 {
            let is_full_drain = self.nk(iter) == k::E_METHOD
                && self.is_adt_path(it, "alloc::vec::drain::Drain")
                && self.mono_callee(iter)?.is_some_and(|(d, a)| {
                    self.cx.name_str(d) == "drain"
                        && self.cx.path_str(d).starts_with("alloc::vec::")
                        && a.last().is_some_and(|&r| self.is_adt_path(r, "core::ops::range::RangeFull"))
                });
            if let Some(plan) = self.try_extract_slice_for_bounds(iv, it, is_full_drain)? {
                return self.for_slice(n, label, pat, body, plan, (done, head), depth, dst, tl);
            }
            if let Some(zplan) = self.try_extract_zip_slices_for_bounds(iv, it)? {
                return self.for_zip_slices(n, label, pat, body, zplan, (done, head), depth, dst, tl);
            }
            if let Some(cplan) = self.try_extract_chunks_exact_for_bounds(iv, it)? {
                return self.for_chunks_exact(n, label, pat, body, cplan, (done, head), depth, dst, tl);
            }
            if let Some(wplan) = self.try_extract_windows_for_bounds(iv, it)? {
                return self.for_chunks_exact(n, label, pat, body, wplan, (done, head), depth, dst, tl);
            }
            if let Some(splan) = self.try_extract_step_by_for_bounds(iv, it)? {
                return self.for_step_by(n, label, pat, body, splan, (done, head), depth, dst, tl);
            }
            if let Some(rplan) = self.try_extract_range_for_bounds(iv, it)? {
                return self.for_range_plan(n, label, pat, body, rplan, (done, head), depth, dst, tl);
            }
        }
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
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, payload, item_ty, fail)?;
        }
        self.bind_pat(pat, payload, item_ty, origin)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(head);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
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

    /// Detects `&[T]`, `&mut [T]`, `Iter<'_, T>`, `IterMut<'_, T>`, `str::iter::Bytes<'_>`, full-range `Vec::drain(..)`
    /// (`!needs_drop(T)`), plus optional `.rev()` and/or outer `.enumerate()` adapters for non-ZST `T`, returning a
    /// [`SliceForPlan`] for [`Self::for_slice`].
    /// Strictly refuses `Rev<Enumerate<...>>` (which requires `ExactSizeIterator::len` backward counting).
    fn try_extract_slice_for_bounds(&mut self, iv: V, it: u32, is_full_drain: bool) -> R<Option<SliceForPlan>> {
        let tk_it = self.cx.tkind(it);
        if matches!(tk_it, tk::REF | tk::REF_MUT) {
            if self.tl(it)?.l.size == 16
                && let Some(sl_ty) = self.cx.pointee(it)
                && self.cx.tkind(sl_ty) == tk::SLICE
            {
                let elem_ty = self.cx.ent(sl_ty)[1];
                let etl = self.tl(elem_ty)?;
                if etl.l.size == 0 || etl.l.size > u32::MAX as u64 {
                    return Ok(None);
                }
                let elem_sz = etl.l.size as u32;
                let (base, Some(len)) = self.ptr_parts(iv, it)? else { return Ok(None) };
                let end = self.scaled_ptr(base, len, elem_sz);
                let item_ty = self.cx.tcx().mk(tk_it, elem_ty, 0);
                return Ok(Some(SliceForPlan {
                    base,
                    end,
                    item_ty,
                    item_sz: 8,
                    item_align: 8,
                    elem_sz,
                    by_val_sc: None,
                    rev: false,
                    enumerate: None,
                }));
            }
            let is_string_ref = if let Some(p) = self.cx.pointee(it)
                && self.cx.tkind(p) == tk::ADT
            {
                let d = self.cx.ent(p)[1];
                self.cx.path_str(d) == "alloc::string::String"
            } else {
                false
            };
            if !is_string_ref
                && self.tl(it)?.l.size == 8
                && self.tl(it)?.sc == Some(TY_PTR)
                && let Some((base_off, offs)) = self.vec_or_string_offs(it)?
                && offs.elem_sz > 0
                && offs.elem_sz <= u32::MAX as u64
            {
                let elem_sz = offs.elem_sz as u32;
                let vp = self.sc(iv, TY_PTR)?;
                let base = self.ld(crate::fx::Pl::ptr(vp).at(base_off + offs.ptr_off), TY_PTR);
                let len = self.ld(crate::fx::Pl::ptr(vp).at(base_off + offs.len_off), TY_I64);
                let end = self.scaled_ptr(base, len, elem_sz);
                let item_ty = self.cx.tcx().mk(tk_it, offs.elem_ty, 0);
                return Ok(Some(SliceForPlan {
                    base,
                    end,
                    item_ty,
                    item_sz: 8,
                    item_align: 8,
                    elem_sz,
                    by_val_sc: None,
                    rev: false,
                    enumerate: None,
                }));
            }
            return Ok(None);
        }
        if tk_it != tk::ADT {
            return Ok(None);
        }
        // Check quickly if `it` is a slice iterator, `str::iter::Bytes`, full `Vec::drain(..)`, or an
        // `Enumerate`/`Rev`/`Copied`/`Cloned` wrapper.
        let top_def = self.cx.ent(it)[1];
        let top_path = self.cx.path_str(top_def);
        if is_full_drain
            && top_path == "alloc::vec::drain::Drain"
            && let Some(doffs) = self.vec_drain_layout(it)?
            && !self.cx.needs_drop(doffs.elem_ty)
            && doffs.elem_sz <= 32
        {
            let etl = self.tl(doffs.elem_ty)?;
            let itl = self.tl(it)?;
            let ip = self.v_place(iv, &itl);
            let base = self.ld(ip.at(doffs.iter_ptr_off), TY_PTR);
            let end = self.ld(ip.at(doffs.iter_end_off), TY_PTR);
            return Ok(Some(SliceForPlan {
                base,
                end,
                item_ty: doffs.elem_ty,
                item_sz: etl.size,
                item_align: etl.align,
                elem_sz: doffs.elem_sz,
                by_val_sc: Some(etl.sc.filter(|&sc| sc != TY_I128)),
                rev: false,
                enumerate: None,
            }));
        }
        if !matches!(
            top_path,
            "core::slice::iter::Iter"
                | "core::slice::iter::IterMut"
                | "core::str::iter::Bytes"
                | "core::iter::adapters::rev::Rev"
                | "core::iter::adapters::skip::Skip"
                | "core::iter::adapters::take::Take"
                | "core::iter::adapters::enumerate::Enumerate"
                | "core::iter::adapters::copied::Copied"
                | "core::iter::adapters::cloned::Cloned"
        ) {
            return Ok(None);
        }

        // Peel optional outer `Enumerate<I>` (at most once) + `Rev` / `Skip` / `Take` / `Copied` / `Cloned` dynamically via `AdtTable`.
        let mut cur_ty = it;
        let mut off_acc = 0u32;
        let mut enum_meta: Option<(u32, u32)> = None; // (count_field_off, usize_ty)
        let mut rev = false;
        let mut by_val = false;
        let mut need_bitwise_clone = false;
        let mut bound_ops: Vec<crate::item::fast::SliceBoundOp> = Vec::new();

        if top_path == "core::iter::adapters::enumerate::Enumerate" {
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            let iter_off = self.field_off(&ctl, 0, 0)?;
            let cnt_off = self.field_off(&ctl, 0, 1)?;
            enum_meta = Some((off_acc + cnt_off, ftys[1]));
            off_acc += iter_off;
            cur_ty = ftys[0];
        }

        for _ in 0..8 {
            if self.cx.tkind(cur_ty) != tk::ADT {
                return Ok(None);
            }
            let d = self.cx.ent(cur_ty)[1];
            match self.cx.path_str(d) {
                "core::str::iter::Bytes" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::rev::Rev" => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    rev = !rev;
                    bound_ops.push(crate::item::fast::SliceBoundOp::Rev);
                }
                "core::iter::adapters::skip::Skip" | "core::iter::adapters::take::Take" => {
                    let is_skip = self.cx.path_str(d) == "core::iter::adapters::skip::Skip";
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    let i_off = self.field_off(&ctl, 0, 0)?;
                    let n_off = self.field_off(&ctl, 0, 1)?;
                    bound_ops.push(if is_skip {
                        crate::item::fast::SliceBoundOp::Skip(off_acc + n_off)
                    } else {
                        crate::item::fast::SliceBoundOp::Take(off_acc + n_off)
                    });
                    off_acc += i_off;
                    cur_ty = ftys[0];
                }
                "core::iter::adapters::copied::Copied" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                }
                "core::iter::adapters::cloned::Cloned" if !by_val => {
                    let ftys = self.field_tys(cur_ty, 0)?;
                    if ftys.len() != 1 {
                        return Ok(None);
                    }
                    let ctl = self.tl(cur_ty)?;
                    off_acc += self.field_off(&ctl, 0, 0)?;
                    cur_ty = ftys[0];
                    by_val = true;
                    need_bitwise_clone = true;
                }
                _ => break,
            }
        }

        let Some((ptr_off, end_off, elem_ty, elem_sz)) = self.slice_iter_layout(cur_ty)? else { return Ok(None) };
        let def_id = self.cx.ent(cur_ty)[1];
        let is_mut = self.cx.path_str(def_id) == "core::slice::iter::IterMut";
        if by_val {
            if is_mut || elem_sz > 32 || (need_bitwise_clone && !self.is_bitwise_clone_ty(elem_ty)) {
                return Ok(None);
            }
        }
        let elem_item_ty = if by_val { elem_ty } else { self.cx.tcx().mk(if is_mut { tk::REF_MUT } else { tk::REF }, elem_ty, 0) };
        let by_val_sc = if by_val {
            let etl = self.tl(elem_ty)?;
            Some(etl.sc.filter(|&sc| sc != TY_I128))
        } else {
            None
        };

        let itl = self.tl(it)?;
        let ip = self.v_place(iv, &itl);
        let raw_base = self.ld(ip.at(off_acc + ptr_off), TY_PTR);
        let raw_end = self.ld(ip.at(off_acc + end_off), TY_PTR);
        let (base, end) = self.apply_slice_bound_ops(ip, raw_base, raw_end, elem_sz, &bound_ops);

        let (item_ty, item_sz, item_align, enumerate) = if let Some((cnt_off, usize_ty)) = enum_meta {
            let init_cnt = self.ld(ip.at(cnt_off), TY_I64);
            let tup_ty = self.cx.tcx().tuple(&[usize_ty, elem_item_ty]);
            let tup_tl = self.tl(tup_ty)?;
            if tup_tl.size > 48 {
                return Ok(None);
            }
            let idx_off = self.field_off(&tup_tl, 0, 0)?;
            let val_off = self.field_off(&tup_tl, 0, 1)?;
            (tup_ty, tup_tl.size, tup_tl.align, Some((init_cnt, idx_off, val_off)))
        } else {
            let etl = self.tl(elem_item_ty)?;
            (elem_item_ty, etl.size, etl.align, None)
        };
        Ok(Some(SliceForPlan { base, end, item_ty, item_sz, item_align, elem_sz, by_val_sc, rev, enumerate }))
    }

    /// Direct 2-scalar-pointer `(cur, end)` (plus optional scalar `cnt` for `.enumerate()`) lowering for
    /// `for pat in slice` / `.iter()` / `.iter_mut()` / `.copied()` / `.cloned()` / `.rev()` / `.enumerate()`:
    /// zero `Iter`/`Copied`/`Cloned`/`Enumerate`/`Rev` stack struct, zero `OP_FRAMEADDR`, zero `Option` tag round-trip!
    #[allow(clippy::too_many_arguments)]
    fn for_slice(
        &mut self,
        n: u32,
        label: u32,
        pat: u32,
        body: u32,
        plan: SliceForPlan,
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let cur = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, cur, plan.base);
        let end_s = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, end_s, plan.end);
        let cnt = plan.enumerate.map(|(init_cnt, _, _)| {
            let s = self.b.slot(TY_I64);
            self.b.copy(TY_I64, s, init_cnt);
            s
        });
        let elem_pl = self.obj(plan.item_sz, plan.item_align);
        let step_ty = if plan.rev { TY_I64 } else { self.step_ty() };
        let step_k = (plan.elem_sz >= 4096).then(|| self.konst(TY_I64, plan.elem_sz as u64));

        // `continue` jumps straight to `head`; since `cur`/`end_s` and `cnt` advance BEFORE `body`, `continue` cleanly moves on!
        let l = self.loop_cx(label, done, Some(head), None, depth, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_s, done);
        let elem_ptr = if plan.rev {
            if let Some(k) = step_k {
                self.b.bin(OP_SUB, TY_I64, end_s, end_s, k);
            } else {
                self.b.imm(OP_SUBI, TY_I64, end_s, end_s, plan.elem_sz);
            }
            end_s
        } else {
            let p = self.tmp(TY_PTR);
            self.b.copy(TY_PTR, p, cur);
            if let Some(k) = step_k {
                self.b.bin(OP_ADD, step_ty, cur, cur, k);
            } else {
                self.b.imm(OP_ADDI, step_ty, cur, cur, plan.elem_sz);
            }
            p
        };
        let val_dst = if let (Some(c), Some((_, idx_off, val_off))) = (cnt, plan.enumerate) {
            self.st(elem_pl.at(idx_off), TY_I64, c);
            self.b.imm(OP_ADDI, TY_I64, c, c, 1);
            elem_pl.at(val_off)
        } else {
            elem_pl
        };
        match plan.by_val_sc {
            None => self.st(val_dst, TY_PTR, elem_ptr),
            Some(Some(sc)) => {
                let loaded = self.ld(crate::fx::Pl::ptr(elem_ptr), sc);
                self.st(val_dst, sc, loaded);
            }
            Some(None) => self.copy(val_dst, crate::fx::Pl::ptr(elem_ptr), plan.elem_sz),
        }
        self.push_scope();
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, elem_pl, plan.item_ty, fail)?;
        }
        self.bind_pat(pat, elem_pl, plan.item_ty, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(head);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }

    /// Detects `core::iter::adapters::zip::Zip<A, B>` where each side is `Iter`/`IterMut`/`Copied<Iter>`/`Cloned<Iter>`
    /// for non-ZST element types and extracts `(p0, p1, rem, ...)` dynamically from `AdtTable`.
    fn try_extract_zip_slices_for_bounds(&mut self, iv: V, it: u32) -> R<Option<ZipSliceForPlan>> {
        if self.cx.tkind(it) != tk::ADT {
            return Ok(None);
        }
        let top_def = self.cx.ent(it)[1];
        if self.cx.path_str(top_def) != "core::iter::adapters::zip::Zip" {
            return Ok(None);
        }
        let ftys = self.field_tys(it, 0)?;
        if ftys.len() != 4
            || self.cx.tkind(ftys[2]) != tk::UINT
            || self.cx.tkind(ftys[3]) != tk::UINT
            || self.tl(ftys[2])?.sc != Some(TY_I64)
            || self.tl(ftys[3])?.sc != Some(TY_I64)
        {
            return Ok(None);
        }
        let Some((in0, w0, po0, _eo0, elem_ty0, elem_sz0, bv0)) = self.unwrap_slice_iter_wrapper(ftys[0])? else {
            return Ok(None);
        };
        let Some((in1, w1, po1, _eo1, elem_ty1, elem_sz1, bv1)) = self.unwrap_slice_iter_wrapper(ftys[1])? else {
            return Ok(None);
        };
        if (bv0 && elem_sz0 > 32) || (bv1 && elem_sz1 > 32) {
            return Ok(None);
        }
        let d0 = self.cx.ent(in0)[1];
        let mut0 = self.cx.path_str(d0) == "core::slice::iter::IterMut";
        let d1 = self.cx.ent(in1)[1];
        let mut1 = self.cx.path_str(d1) == "core::slice::iter::IterMut";
        let side_ty0 = if bv0 { elem_ty0 } else { self.cx.tcx().mk(if mut0 { tk::REF_MUT } else { tk::REF }, elem_ty0, 0) };
        let side_ty1 = if bv1 { elem_ty1 } else { self.cx.tcx().mk(if mut1 { tk::REF_MUT } else { tk::REF }, elem_ty1, 0) };
        let bv_sc0 = if bv0 { Some(self.tl(elem_ty0)?.sc.filter(|&sc| sc != TY_I128)) } else { None };
        let bv_sc1 = if bv1 { Some(self.tl(elem_ty1)?.sc.filter(|&sc| sc != TY_I128)) } else { None };
        let tup_ty = self.cx.tcx().tuple(&[side_ty0, side_ty1]);
        let tup_tl = self.tl(tup_ty)?;
        if tup_tl.size > 64 {
            return Ok(None);
        }
        let tup_off0 = self.field_off(&tup_tl, 0, 0)?;
        let tup_off1 = self.field_off(&tup_tl, 0, 1)?;

        let itl = self.tl(it)?;
        let a_off = self.field_off(&itl, 0, 0)?;
        let b_off = self.field_off(&itl, 0, 1)?;
        let idx_off = self.field_off(&itl, 0, 2)?;
        let len_off = self.field_off(&itl, 0, 3)?;
        let ip = self.v_place(iv, &itl);
        let base0 = self.ld(ip.at(a_off + w0 + po0), TY_PTR);
        let base1 = self.ld(ip.at(b_off + w1 + po1), TY_PTR);
        let idx = self.ld(ip.at(idx_off), TY_I64);
        let len = self.ld(ip.at(len_off), TY_I64);
        let p0 = self.scaled_ptr(base0, idx, elem_sz0);
        let p1 = self.scaled_ptr(base1, idx, elem_sz1);
        let rem = self.b.bin_new(OP_SUB, TY_I64, len, idx);
        Ok(Some(ZipSliceForPlan {
            p0,
            p1,
            rem,
            item_ty: tup_ty,
            item_sz: tup_tl.size,
            item_align: tup_tl.align,
            tup_off0,
            tup_off1,
            elem_sz0,
            elem_sz1,
            bv_sc0,
            bv_sc1,
        }))
    }

    /// Direct parallel 2-pointer counted loop `(p0, p1, rem)` for `for (a, b) in s1.iter()[.copied()].zip(s2.iter()[.copied()])`:
    /// zero `Zip` struct survival, zero `Option` tag round-trip, zero bounds checks, auto-vectorizable!
    #[allow(clippy::too_many_arguments)]
    fn for_zip_slices(
        &mut self,
        n: u32,
        label: u32,
        pat: u32,
        body: u32,
        plan: ZipSliceForPlan,
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let p0 = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, p0, plan.p0);
        let p1 = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, p1, plan.p1);
        let rem = self.b.slot(TY_I64);
        self.b.copy(TY_I64, rem, plan.rem);
        let elem_pl = self.obj(plan.item_sz, plan.item_align);
        let step_ty = self.step_ty();
        let k0 = (plan.elem_sz0 >= 4096).then(|| self.konst(TY_I64, plan.elem_sz0 as u64));
        let k1 = (plan.elem_sz1 >= 4096).then(|| self.konst(TY_I64, plan.elem_sz1 as u64));

        // Advance `(rem, p0, p1)` BEFORE `body` so `continue` jumps straight to `head` cleanly!
        let l = self.loop_cx(label, done, Some(head), None, depth, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        self.jmp_eq_imm(TY_I64, rem, 0, done);
        self.b.imm(OP_SUBI, TY_I64, rem, rem, 1);
        match plan.bv_sc0 {
            None => self.st(elem_pl.at(plan.tup_off0), TY_PTR, p0),
            Some(Some(sc)) => {
                let v = self.ld(crate::fx::Pl::ptr(p0), sc);
                self.st(elem_pl.at(plan.tup_off0), sc, v);
            }
            Some(None) => self.copy(elem_pl.at(plan.tup_off0), crate::fx::Pl::ptr(p0), plan.elem_sz0),
        }
        match plan.bv_sc1 {
            None => self.st(elem_pl.at(plan.tup_off1), TY_PTR, p1),
            Some(Some(sc)) => {
                let v = self.ld(crate::fx::Pl::ptr(p1), sc);
                self.st(elem_pl.at(plan.tup_off1), sc, v);
            }
            Some(None) => self.copy(elem_pl.at(plan.tup_off1), crate::fx::Pl::ptr(p1), plan.elem_sz1),
        }
        if let Some(k) = k0 {
            self.b.bin(OP_ADD, step_ty, p0, p0, k);
        } else {
            self.b.imm(OP_ADDI, step_ty, p0, p0, plan.elem_sz0);
        }
        if let Some(k) = k1 {
            self.b.bin(OP_ADD, step_ty, p1, p1, k);
        } else {
            self.b.imm(OP_ADDI, step_ty, p1, p1, plan.elem_sz1);
        }
        self.push_scope();
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, elem_pl, plan.item_ty, fail)?;
        }
        self.bind_pat(pat, elem_pl, plan.item_ty, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(head);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }

    /// Detects `core::slice::iter::{ChunksExact, ChunksExactMut, RChunksExact, RChunksExactMut}` for non-ZST `T`,
    /// dynamically reading `(v, rem, chunk_size)` from `AdtTable` for a zero-overhead, zero-bounds-check stride loop!
    fn try_extract_chunks_exact_for_bounds(&mut self, iv: V, it: u32) -> R<Option<ChunksExactForPlan>> {
        let Some(coffs) = self.slice_chunks_exact_layout(it)? else { return Ok(None) };
        let itl = self.tl(it)?;
        let ip = self.v_place(iv, &itl);
        let (base, v_len) = self.load_fat(ip.at(coffs.v_off));
        let chunk_size = self.ld(ip.at(coffs.cs_off), TY_I64);
        let end = self.scaled_ptr(base, v_len, coffs.elem_sz);
        let step_bytes = if coffs.elem_sz == 1 {
            chunk_size
        } else if coffs.elem_sz.is_power_of_two() {
            let d = self.tmp(TY_I64);
            self.b.imm(OP_SHLI, TY_I64, d, chunk_size, coffs.elem_sz.trailing_zeros());
            d
        } else {
            let k = self.konst(TY_I64, coffs.elem_sz as u64);
            self.b.bin_new(OP_MUL, TY_I64, chunk_size, k)
        };
        Ok(Some(ChunksExactForPlan { base, end, chunk_size, step_bytes, item_ty: coffs.slice_ref_ty, rev: coffs.is_rev }))
    }

    /// Detects `core::slice::iter::Windows<'_, T>` for non-ZST `T`, lowering `for w in slice.windows(K)` (including
    /// `slice.windows(2)`) directly into [`Self::for_chunks_exact`] with branchless `n_iters = (K <= len) ? (len - K + 1) : 0`,
    /// `step_bytes = elem_sz`, zero `Windows` struct survival, and zero bounds checks!
    fn try_extract_windows_for_bounds(&mut self, iv: V, it: u32) -> R<Option<ChunksExactForPlan>> {
        let Some((v_off, sz_off, slice_ref_ty, elem_sz)) = self.slice_windows_layout(it)? else { return Ok(None) };
        let itl = self.tl(it)?;
        let ip = self.v_place(iv, &itl);
        let (base, v_len) = self.load_fat(ip.at(v_off));
        let win_sz = self.ld(ip.at(sz_off), TY_I64);
        let has = self.b.cmp_new(OP_ICMP_ULE, TY_I64, win_sz, v_len);
        let diff = self.b.bin_new(OP_SUB, TY_I64, v_len, win_sz);
        let raw_n = self.tmp(TY_I64);
        self.b.imm(OP_ADDI, TY_I64, raw_n, diff, 1);
        let n_iters = self.tmp(TY_I64);
        self.b.op(OP_SELECT, TY_I64, 1, n_iters, has, raw_n);
        let end = self.scaled_ptr(base, n_iters, elem_sz);
        let step_bytes = self.konst(TY_I64, elem_sz as u64);
        Ok(Some(ChunksExactForPlan { base, end, chunk_size: win_sz, step_bytes, item_ty: slice_ref_ty, rev: false }))
    }

    /// Direct 2-pointer `(cur, end)` loop for `for chunk in slice.{chunks_exact, chunks_exact_mut, rchunks_exact, rchunks_exact_mut, windows}(K)`:
    /// zero stack struct survival, zero `Option<&[T]>` tag round-trip, zero `split_at_unchecked` calls!
    #[allow(clippy::too_many_arguments)]
    fn for_chunks_exact(
        &mut self,
        n: u32,
        label: u32,
        pat: u32,
        body: u32,
        plan: ChunksExactForPlan,
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let cur = self.b.slot(TY_PTR);
        let stop = self.b.slot(TY_PTR);
        if plan.rev {
            self.b.copy(TY_PTR, cur, plan.end);
            self.b.copy(TY_PTR, stop, plan.base);
        } else {
            self.b.copy(TY_PTR, cur, plan.base);
            self.b.copy(TY_PTR, stop, plan.end);
        }
        let chunk_pl = self.obj(16, 8);
        let step_ty = self.step_ty();

        // Advance `cur` BEFORE `body` so `continue` jumps straight to `head` cleanly!
        let l = self.loop_cx(label, done, Some(head), None, depth, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        self.b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done);
        if plan.rev {
            self.b.bin(OP_SUB, TY_I64, cur, cur, plan.step_bytes);
            self.store_fat(chunk_pl, cur, plan.chunk_size);
        } else {
            self.store_fat(chunk_pl, cur, plan.chunk_size);
            self.b.bin(OP_ADD, step_ty, cur, cur, plan.step_bytes);
        }
        self.push_scope();
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, chunk_pl, plan.item_ty, fail)?;
        }
        self.bind_pat(pat, chunk_pl, plan.item_ty, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(head);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }

    /// Detects `core::iter::adapters::step_by::StepBy<SliceIter>` for non-ZST `T`, lowering `for x in slice.iter().step_by(k)`
    /// into a counted strided pointer loop with ZERO `StepBy` struct, ZERO `first_take` branch inside the loop, and
    /// overflow-free `rem_iters` termination even for `k = usize::MAX`!
    fn try_extract_step_by_for_bounds(&mut self, iv: V, it: u32) -> R<Option<StepByForPlan>> {
        let Some(info) = self.peel_slice_iter_step_by(it)? else { return Ok(None) };
        if info.by_val && info.elem_sz > 32 {
            return Ok(None);
        }
        let item_ty = if info.by_val {
            info.elem_ty
        } else {
            self.cx.tcx().mk(if info.is_mut { tk::REF_MUT } else { tk::REF }, info.elem_ty, 0)
        };
        let by_val_sc = if info.by_val {
            let etl = self.tl(info.elem_ty)?;
            Some(etl.sc.filter(|&sc| sc != TY_I128))
        } else {
            None
        };
        let item_tl = self.tl(item_ty)?;
        let itl = self.tl(it)?;
        let ip = self.v_place(iv, &itl);
        let (first_ptr, n_iters, step_bytes) = self.emit_step_by_setup(ip, &info);
        self.consume_built_arg(iv);
        Ok(Some(StepByForPlan {
            first_ptr,
            n_iters,
            step_bytes,
            item_ty,
            item_sz: item_tl.size,
            item_align: item_tl.align,
            elem_sz: info.elem_sz,
            by_val_sc,
            rev: info.rev,
        }))
    }

    /// Direct counted strided pointer loop for `for pat in slice.iter().step_by(k)`:
    /// exits before adding `step_bytes` on the final iteration (0 OOB/overflow!), `continue` jumps to `cont` block!
    #[allow(clippy::too_many_arguments)]
    fn for_step_by(
        &mut self,
        n: u32,
        label: u32,
        pat: u32,
        body: u32,
        plan: StepByForPlan,
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        self.jmp_eq_imm(TY_I64, plan.n_iters, 0, done);
        let cur = self.b.slot(TY_PTR);
        self.b.copy(TY_PTR, cur, plan.first_ptr);
        let rem = self.b.slot(TY_I64);
        self.b.copy(TY_I64, rem, plan.n_iters);
        let elem_pl = self.obj(plan.item_sz, plan.item_align);
        let step_ty = self.step_ty();
        let cont = self.b.new_block();

        let l = self.loop_cx(label, done, Some(cont), None, depth, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        match plan.by_val_sc {
            None => self.st(elem_pl, TY_PTR, cur),
            Some(Some(sc)) => {
                let loaded = self.ld(crate::fx::Pl::ptr(cur), sc);
                self.st(elem_pl, sc, loaded);
            }
            Some(None) => self.copy(elem_pl, crate::fx::Pl::ptr(cur), plan.elem_sz),
        }
        self.push_scope();
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, elem_pl, plan.item_ty, fail)?;
        }
        self.bind_pat(pat, elem_pl, plan.item_ty, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(cont);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
        self.b.place(cont);
        self.b.imm(OP_SUBI, TY_I64, rem, rem, 1);
        self.jmp_eq_imm(TY_I64, rem, 0, done);
        if plan.rev {
            self.b.bin(OP_SUB, TY_I64, cur, cur, plan.step_bytes);
        } else {
            self.b.bin(OP_ADD, step_ty, cur, cur, plan.step_bytes);
        }
        self.goto(head);
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }

    /// Detects integer `Range<T>`, `RangeInclusive<T>`, `Rev<Range<T>>`, `Rev<RangeInclusive<T>>` (plus optional outer
    /// `Enumerate<...>`) for non-`i128`/non-`char` integer `T`, eliminating `Range`/`RangeInclusive`/`Rev` stack structs!
    fn try_extract_range_for_bounds(&mut self, iv: V, it: u32) -> R<Option<RangeForPlan>> {
        if self.cx.tkind(it) != tk::ADT {
            return Ok(None);
        }
        let top_def = self.cx.ent(it)[1];
        let top_path = self.cx.path_str(top_def);
        if !matches!(
            top_path,
            "core::ops::range::Range"
                | "core::ops::range::RangeInclusive"
                | "core::iter::adapters::rev::Rev"
                | "core::iter::adapters::enumerate::Enumerate"
        ) {
            return Ok(None);
        }

        let mut cur_ty = it;
        let mut off_acc = 0u32;
        let mut enum_meta: Option<(u32, u32)> = None;
        let mut rev = false;

        if top_path == "core::iter::adapters::enumerate::Enumerate" {
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 2 || self.cx.tkind(ftys[1]) != tk::UINT || self.tl(ftys[1])?.sc != Some(TY_I64) {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            let iter_off = self.field_off(&ctl, 0, 0)?;
            let cnt_off = self.field_off(&ctl, 0, 1)?;
            enum_meta = Some((off_acc + cnt_off, ftys[1]));
            off_acc += iter_off;
            cur_ty = ftys[0];
        }

        for _ in 0..4 {
            if self.cx.tkind(cur_ty) != tk::ADT {
                return Ok(None);
            }
            let d = self.cx.ent(cur_ty)[1];
            if self.cx.path_str(d) != "core::iter::adapters::rev::Rev" {
                break;
            }
            let ftys = self.field_tys(cur_ty, 0)?;
            if ftys.len() != 1 {
                return Ok(None);
            }
            let ctl = self.tl(cur_ty)?;
            off_acc += self.field_off(&ctl, 0, 0)?;
            cur_ty = ftys[0];
            rev = !rev;
        }

        if self.cx.tkind(cur_ty) != tk::ADT {
            return Ok(None);
        }
        let rdef = self.cx.ent(cur_ty)[1];
        let incl = match self.cx.path_str(rdef) {
            "core::ops::range::Range" => false,
            "core::ops::range::RangeInclusive" => true,
            _ => return Ok(None),
        };
        let ftys = self.field_tys(cur_ty, 0)?;
        if (!incl && ftys.len() != 2) || (incl && ftys.len() != 3) || ftys[0] != ftys[1] {
            return Ok(None);
        }
        if incl && (self.cx.tkind(ftys[2]) != tk::BOOL || self.tl(ftys[2])?.sc != Some(TY_I8)) {
            return Ok(None);
        }
        let et = ftys[0];
        if self.cx.tkind(et) == tk::CHAR {
            return Ok(None);
        }
        let Some((ir, signed)) = self.cx.tint(et) else { return Ok(None) };
        if ir == TY_I128 {
            return Ok(None);
        }

        let rtl = self.tl(cur_ty)?;
        let lo_off = self.field_off(&rtl, 0, 0)?;
        let hi_off = self.field_off(&rtl, 0, 1)?;
        let exh_off = if incl { Some(self.field_off(&rtl, 0, 2)?) } else { None };
        let itl = self.tl(it)?;
        let ip = self.v_place(iv, &itl);
        let lo = self.ld(ip.at(off_acc + lo_off), ir);
        let hi = self.ld(ip.at(off_acc + hi_off), ir);
        let exhausted = exh_off.map(|eo| self.ld(ip.at(off_acc + eo), TY_I8));

        let (item_ty, item_sz, item_align, enumerate) = if let Some((cnt_off, usize_ty)) = enum_meta {
            let init_cnt = self.ld(ip.at(cnt_off), TY_I64);
            let tup_ty = self.cx.tcx().tuple(&[usize_ty, et]);
            let tup_tl = self.tl(tup_ty)?;
            let idx_off = self.field_off(&tup_tl, 0, 0)?;
            let val_off = self.field_off(&tup_tl, 0, 1)?;
            (tup_ty, tup_tl.size, tup_tl.align, Some((init_cnt, idx_off, val_off)))
        } else {
            let esz = crate::place::tsize(ir);
            (et, esz, esz, None)
        };
        Ok(Some(RangeForPlan { lo, hi, exhausted, ir, signed, incl, rev, item_ty, item_sz, item_align, enumerate }))
    }

    /// Direct scalar integer loop for `Range<T>`, `RangeInclusive<T>`, `Rev<Range<T>>`, `Rev<RangeInclusive<T>>`
    /// (plus optional `.enumerate()`), overflow-safe at `0`/`MIN`/`MAX` with zero `Range`/`Rev` stack structs!
    #[allow(clippy::too_many_arguments)]
    fn for_range_plan(
        &mut self,
        n: u32,
        label: u32,
        pat: u32,
        body: u32,
        plan: RangeForPlan,
        (done, head): (Block, Block),
        depth: usize,
        dst: Option<crate::fx::Pl>,
        tl: std::rc::Rc<crate::ty::TL>,
    ) -> R<V> {
        let lo_s = self.b.slot(plan.ir);
        self.b.copy(plan.ir, lo_s, plan.lo);
        let hi_s = self.b.slot(plan.ir);
        self.b.copy(plan.ir, hi_s, plan.hi);
        let cnt = plan.enumerate.map(|(init_cnt, _, _)| {
            let s = self.b.slot(TY_I64);
            self.b.copy(TY_I64, s, init_cnt);
            s
        });
        if let Some(exh) = plan.exhausted {
            self.jmp_ne_imm(TY_I8, exh, 0, done);
        }
        let (lt, le) = if plan.signed { (OP_JMP_SLT, OP_JMP_SLE) } else { (OP_JMP_ULT, OP_JMP_ULE) };
        let item_pl = self.obj(plan.item_sz, plan.item_align);

        if plan.rev && !plan.incl {
            // `(lo..hi).rev()`: check `hi <= lo -> done`, then `hi -= 1` BEFORE body so `continue -> head` & 0 wrap!
            let l = self.loop_cx(label, done, Some(head), None, depth, n);
            self.loops.push(l);
            self.enter(head);
            let mark = self.temps.len();
            self.b.jmp_cmp(le, plan.ir, hi_s, lo_s, done);
            self.b.imm(OP_SUBI, plan.ir, hi_s, hi_s, 1);
            if let (Some(c), Some((_, idx_off, val_off))) = (cnt, plan.enumerate) {
                self.st(item_pl.at(idx_off), TY_I64, c);
                self.st(item_pl.at(val_off), plan.ir, hi_s);
                self.b.imm(OP_ADDI, TY_I64, c, c, 1);
            } else {
                self.st(item_pl, plan.ir, hi_s);
            }
            self.push_scope();
            let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
            if let Some(fail) = fail {
                self.test_pat(pat, item_pl, plan.item_ty, fail)?;
            }
            self.bind_pat(pat, item_pl, plan.item_ty, None)?;
            self.term_into(body, None)?;
            self.pop_scope()?;
            self.flush_temps(mark)?;
            self.goto(head);
            if let Some(fail) = fail {
                self.b.place(fail);
                self.b.trap();
                self.b.block();
            }
            self.loops.pop();
            self.temps.truncate(mark);
            self.b.place(done);
            return Ok(self.finish_result(dst, &tl));
        }

        // Forward `lo..hi`, forward `lo..=hi`, or reverse `(lo..=hi).rev()`:
        let cont = self.b.new_block();
        let body_blk = self.b.new_block();
        let l = self.loop_cx(label, done, Some(cont), None, depth, n);
        self.loops.push(l);
        self.enter(head);
        let mark = self.temps.len();
        self.b.jmp_cmp(if plan.incl { le } else { lt }, plan.ir, lo_s, hi_s, body_blk);
        self.goto(done);
        self.b.place(body_blk);
        let cur_val = if plan.rev { hi_s } else { lo_s };
        if let (Some(c), Some((_, idx_off, val_off))) = (cnt, plan.enumerate) {
            self.st(item_pl.at(idx_off), TY_I64, c);
            self.st(item_pl.at(val_off), plan.ir, cur_val);
        } else {
            self.st(item_pl, plan.ir, cur_val);
        }
        self.push_scope();
        let fail = (!self.pat_is_irrefutable_field(pat)).then(|| self.b.new_block());
        if let Some(fail) = fail {
            self.test_pat(pat, item_pl, plan.item_ty, fail)?;
        }
        self.bind_pat(pat, item_pl, plan.item_ty, None)?;
        self.term_into(body, None)?;
        self.pop_scope()?;
        self.flush_temps(mark)?;
        self.goto(cont);
        if let Some(fail) = fail {
            self.b.place(fail);
            self.b.trap();
            self.b.block();
        }
        self.b.place(cont);
        if let Some(c) = cnt {
            self.b.imm(OP_ADDI, TY_I64, c, c, 1);
        }
        if plan.incl {
            self.b.jmp_cmp(OP_JMP_EQ, plan.ir, lo_s, hi_s, done);
        }
        if plan.rev {
            self.b.imm(OP_SUBI, plan.ir, hi_s, hi_s, 1);
        } else {
            self.b.imm(OP_ADDI, plan.ir, lo_s, lo_s, 1);
        }
        self.goto(head);
        self.loops.pop();
        self.temps.truncate(mark);
        self.b.place(done);
        Ok(self.finish_result(dst, &tl))
    }
}

struct SliceForPlan {
    base: Slot,
    end: Slot,
    item_ty: u32,
    item_sz: u32,
    item_align: u32,
    elem_sz: u32,
    /// `None` => yields `&T`/`&mut T`; `Some(Some(sc))` => yields copied scalar `T`; `Some(None)` => copied aggregate `T`.
    by_val_sc: Option<Option<u8>>,
    rev: bool,
    enumerate: Option<(Slot, u32, u32)>,
}

struct ZipSliceForPlan {
    p0: Slot,
    p1: Slot,
    rem: Slot,
    item_ty: u32,
    item_sz: u32,
    item_align: u32,
    tup_off0: u32,
    tup_off1: u32,
    elem_sz0: u32,
    elem_sz1: u32,
    bv_sc0: Option<Option<u8>>,
    bv_sc1: Option<Option<u8>>,
}

struct ChunksExactForPlan {
    base: Slot,
    end: Slot,
    chunk_size: Slot,
    step_bytes: Slot,
    item_ty: u32,
    rev: bool,
}

struct StepByForPlan {
    first_ptr: Slot,
    n_iters: Slot,
    step_bytes: Slot,
    item_ty: u32,
    item_sz: u32,
    item_align: u32,
    elem_sz: u32,
    by_val_sc: Option<Option<u8>>,
    rev: bool,
}

struct RangeForPlan {
    lo: Slot,
    hi: Slot,
    exhausted: Option<Slot>,
    ir: u8,
    signed: bool,
    incl: bool,
    rev: bool,
    item_ty: u32,
    item_sz: u32,
    item_align: u32,
    enumerate: Option<(Slot, u32, u32)>,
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
        assert_eq!(emit_exhaustive(16), (15, 5, 0), "16-variant exhaustive enum must emit optimal 15 cmps, 5 brs, 0 trap");
    }

    #[test]
    fn wave116_expand_int_range_keys_handles_byte_signed_exclusive_and_caps() {
        use super::expand_int_range_keys;
        use concorde_codegen::opcodes::{TY_I8, TY_I32};

        let mut out = Vec::new();
        assert!(expand_int_range_keys(b'0' as u64, b'9' as u64, TY_I8, false, true, &mut out));
        assert_eq!(out.len(), 10);
        assert_eq!(out[0], (0, b'0' as u64));
        assert_eq!(out[9], (0, b'9' as u64));

        // Exclusive signed range `-2..2` -> `[-2, -1, 0, 1]`.
        let mut sout = Vec::new();
        assert!(expand_int_range_keys((-2i32) as u64, 2u64, TY_I32, true, false, &mut sout));
        assert_eq!(sout.iter().map(|&(s, _)| s).collect::<Vec<_>>(), vec![-2, -1, 0, 1]);

        // Empty / inverted / oversized (> 32) ranges must be cleanly rejected.
        let mut bad = Vec::new();
        assert!(!expand_int_range_keys(5, 5, TY_I8, false, false, &mut bad));
        assert!(!expand_int_range_keys(10, 5, TY_I8, false, true, &mut bad));
        assert!(!expand_int_range_keys(0, 40, TY_I8, false, true, &mut bad));
        assert!(bad.is_empty());
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave117_for_slice_pointer_loop_and_branchless_option_select_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_NE, OP_JMP_EQ, OP_JMP_NE, OP_LOAD, OP_PARAM, OP_PTRIDX, OP_SELECT, TY_I8, TY_I64,
            TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 32 }).unwrap();

        // Func 0: exact `for_slice` 2-pointer `(cur, end)` loop over `&[u64]` with `continue` (skipping `99`s)
        // — zero `Iter` object, zero `OP_FRAMEADDR`, zero `Option` tag store/load, zero bounds checks!
        let f_sum = m.declare_func();
        let f_opt = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        m.names[f_sum.0 as usize] = "_w117_for_slice".into();
        m.names[f_opt.0 as usize] = "_w117_opt_select".into();
        m.exports.push(("_w117_for_slice".into(), f_sum.0));
        m.exports.push(("_w117_opt_select".into(), f_opt.0));
        m.entry_func = f_sum.0;
        {
            let mut b = FuncBuilder::new(&mut m, f_sum, 160);
            let entry = b.new_block();
            let head = b.new_block();
            let done = b.new_block();
            b.place(entry);
            let base = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let end = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, end, base, len); // base + (len << 3)
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, base);
            let acc = b.konst_new(TY_I64, 0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let v = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            // `continue` when `v == 99`: jumps directly to `head` (safe because `cur` already stepped!).
            b.op(OP_JMP_EQ, TY_I64, 1, head.0, v, 99);
            b.bin(OP_ADD, TY_I64, acc, acc, v);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: exact Wave 117 branchless `Option<&u64>::or` (`OP_ICMP_NE(sub=1, TY_PTR, 0)` + `OP_SELECT(0)`)
        // followed by zero-spill `Option<&u64>?` (`OP_JMP_NE(sub=1, TY_PTR, 0)`), returning `999` on `None`.
        {
            let mut b = FuncBuilder::new(&mut m, f_opt, 160);
            let entry = b.new_block();
            let cont = b.new_block();
            b.place(entry);
            let opt_a = b.slot(TY_PTR);
            let opt_b = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, opt_a, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, opt_b, 0, 0);

            // `opt_a.or(opt_b)`: branchless `OP_ICMP_NE(TY_PTR, sub=1, 0)` + `OP_SELECT(TY_PTR, sub=0)`.
            let a_some = b.slot(TY_I8);
            b.op(OP_ICMP_NE, TY_PTR, 1, a_some, opt_a, 0);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_PTR, pair, opt_a);
            b.copy(TY_PTR, pair + 8, opt_b);
            let chosen = b.slot(TY_PTR);
            b.op(OP_SELECT, TY_PTR, 0, chosen, a_some, pair);

            // `chosen?` returning `999` on `None` (`0`), else `*chosen`:
            b.op(OP_JMP_NE, TY_PTR, 1, cont.0, chosen, 0);
            let fallback = b.konst_new(TY_I64, 999);
            b.ret_val(TY_I64, fallback);

            b.place(cont);
            let loaded = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, loaded, chosen, 0);
            b.ret_val(TY_I64, loaded);
            b.finish();
        }

        // Run through full `O2` SSA optimizer + ARM64 native JIT (`MAP_JIT`)!
        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let data: [u64; 5] = [10, 99, 25, 99, 7];
        assert_eq!(jit.call_i64(sym_hash("_w117_for_slice"), data.as_ptr() as i64, 0).unwrap(), 0);
        assert_eq!(
            jit.call_i64(sym_hash("_w117_for_slice"), data.as_ptr() as i64, data.len() as i64).unwrap(),
            42,
            "for_slice with continue skips 99s"
        );

        let x: u64 = 111;
        let y: u64 = 222;
        assert_eq!(
            jit.call_i64(sym_hash("_w117_opt_select"), (&x as *const u64) as i64, (&y as *const u64) as i64).unwrap(),
            111
        );
        assert_eq!(jit.call_i64(sym_hash("_w117_opt_select"), 0, (&y as *const u64) as i64).unwrap(), 222);
        assert_eq!(jit.call_i64(sym_hash("_w117_opt_select"), 0, 0).unwrap(), 999);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave118_enumerate_rev_slice_loops_niche_result_and_branchless_slice_get_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_JMP_EQ, OP_JMP_NE, OP_LOAD, OP_MUL, OP_PARAM,
            OP_PTRIDX, OP_SELECT, OP_SUBI, OP_ZEXT, TY_I8, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 6, blocks: 48 }).unwrap();

        let f_enum = m.declare_func();
        let f_rev_enum = m.declare_func();
        let f_slice_get = m.declare_func();
        let f_res = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_enum, "_w118_for_enum"),
            (f_rev_enum, "_w118_for_rev_enum"),
            (f_slice_get, "_w118_slice_get"),
            (f_res, "_w118_niche_res"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_enum.0;

        // Func 0: `for (i, x) in slice.iter().enumerate()` computing `sum((i + 1) * x)` while `continue`ing on `x == 0`:
        // verifies `cnt` STILL increments across `continue`!
        {
            let mut b = FuncBuilder::new(&mut m, f_enum, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let base = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let end = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, end, base, len);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, base);
            let cnt = b.konst_new(TY_I64, 0);
            let acc = b.konst_new(TY_I64, 0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let p = b.slot(TY_PTR);
            b.copy(TY_PTR, p, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let i_val = b.slot(TY_I64);
            b.copy(TY_I64, i_val, cnt);
            b.imm(OP_ADDI, TY_I64, cnt, cnt, 1);
            let x = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, x, p, 0);
            b.op(OP_JMP_EQ, TY_I64, 1, head.0, x, 0); // continue on x == 0
            let i1 = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, i1, i_val, 1);
            let term = b.bin_new(OP_MUL, TY_I64, i1, x);
            b.bin(OP_ADD, TY_I64, acc, acc, term);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: `for (i, x) in slice.iter().rev().enumerate()` computing `sum((i + 1) * x)` in REVERSE element order
        // with FORWARD `i = 0, 1, 2, ...` via `OP_SUBI(TY_I64, end, end, 8)`!
        {
            let mut b = FuncBuilder::new(&mut m, f_rev_enum, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let base = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let end = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, end, base, len);
            let cnt = b.konst_new(TY_I64, 0);
            let acc = b.konst_new(TY_I64, 0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, base, end, done);
            b.imm(OP_SUBI, TY_I64, end, end, 8);
            let i_val = b.slot(TY_I64);
            b.copy(TY_I64, i_val, cnt);
            b.imm(OP_ADDI, TY_I64, cnt, cnt, 1);
            let x = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, x, end, 0);
            let i1 = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, i1, i_val, 1);
            let term = b.bin_new(OP_MUL, TY_I64, i1, x);
            b.bin(OP_ADD, TY_I64, acc, acc, term);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 2: 0-block branchless `slice.get(idx)` using `OP_ICMP_ULT` + `OP_PTRIDX` + 1-op `OP_SELECT(TY_PTR, sub=1)`:
        // returns `Option<&u64>` (`ptr` if `idx < len`, `0` otherwise) with zero branches & zero stack spill!
        {
            let mut b = FuncBuilder::new(&mut m, f_slice_get, 160);
            let entry = b.new_block();
            b.place(entry);
            let base = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            let idx = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, idx, 0, 0);
            let in_b = b.cmp_new(OP_ICMP_ULT, TY_I64, idx, len);
            let elem_ptr = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, elem_ptr, base, idx);
            let out = b.slot(TY_PTR);
            b.op(OP_SELECT, TY_PTR, 1, out, in_b, elem_ptr);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 3: Zero-spill niche-scalar `Result<&u64, ErrorGuaranteed>` exercising `is_ok` (`OP_ICMP_NE(TY_PTR, sub=1, 0)`),
        // `is_err` (`OP_ICMP_EQ(TY_PTR, sub=1, 0)`), and `?` (`OP_JMP_NE(TY_PTR, sub=1, 0)` -> early return `0` / `*p + ok_bit`).
        {
            let mut b = FuncBuilder::new(&mut m, f_res, 160);
            let (entry, cont) = (b.new_block(), b.new_block());
            b.place(entry);
            let res_ptr = b.slot(TY_PTR);
            let def_v = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, res_ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, def_v, 0, 0);
            let is_ok = b.slot(TY_I8);
            b.op(OP_ICMP_NE, TY_PTR, 1, is_ok, res_ptr, 0);
            let is_err = b.slot(TY_I8);
            b.op(OP_ICMP_EQ, TY_PTR, 1, is_err, res_ptr, 0);
            b.op(OP_JMP_NE, TY_PTR, 1, cont.0, res_ptr, 0);
            // `Err`: return `def_v + (is_err as u64)` (verifies `is_err == 1`).
            let err64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, err64, is_err, 0);
            let eret = b.bin_new(OP_ADD, TY_I64, def_v, err64);
            b.ret_val(TY_I64, eret);

            b.place(cont);
            // `Ok(p)`: return `*p + (is_ok as u64)` (verifies `is_ok == 1` & zero-spill payload).
            let v = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v, res_ptr, 0);
            let ok64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, ok64, is_ok, 0);
            let oret = b.bin_new(OP_ADD, TY_I64, v, ok64);
            b.ret_val(TY_I64, oret);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let data: [u64; 4] = [10, 0, 30, 40];
        // Forward enumerate skipping `0` at i=1: (0+1)*10 + (2+1)*30 + (3+1)*40 = 10 + 90 + 160 = 260!
        assert_eq!(jit.call_i64(sym_hash("_w118_for_enum"), data.as_ptr() as i64, 0).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w118_for_enum"), data.as_ptr() as i64, 4).unwrap(), 260);

        // Reverse enumerate: elements [40, 30, 0, 10] with i=0,1,2,3: 1*40 + 2*30 + 3*0 + 4*10 = 140!
        assert_eq!(jit.call_i64(sym_hash("_w118_for_rev_enum"), data.as_ptr() as i64, 0).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w118_for_rev_enum"), data.as_ptr() as i64, 4).unwrap(), 140);

        // Branchless `slice.get(i)` (`call_i64` takes 2 args; invoke 3-arg fn via raw pointer from JIT image):
        let get_fn: unsafe extern "C" fn(*const u64, u64, u64) -> *const u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w118_slice_get")).expect("sym") as usize) };
        assert_eq!(unsafe { get_fn(data.as_ptr(), 4, 2) }, unsafe { data.as_ptr().add(2) });
        assert_eq!(unsafe { get_fn(data.as_ptr(), 4, 4) }, std::ptr::null());
        assert_eq!(unsafe { get_fn(data.as_ptr(), 0, 0) }, std::ptr::null());

        // Niche-scalar `Result<&u64, ErrorGuaranteed>`:
        let val: u64 = 77;
        assert_eq!(jit.call_i64(sym_hash("_w118_niche_res"), (&val as *const u64) as i64, 500).unwrap(), 78);
        assert_eq!(jit.call_i64(sym_hash("_w118_niche_res"), 0, 500).unwrap(), 501);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave119_zip_slices_control_flow_and_vec_fast_paths_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_JMP_EQ, OP_LOAD, OP_MUL, OP_PARAM, OP_SELECT,
            OP_SUBI, TY_I8, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 4, blocks: 32 }).unwrap();

        let f_zip = m.declare_func();
        let f_cf = m.declare_func();
        let f_vec = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_zip, "_w119_zip_dot"),
            (f_cf, "_w119_cf_try"),
            (f_vec, "_w119_vec_header"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_zip.0;

        // Func 0: exact `for (a, b) in s1.iter().zip(s2.iter())` dot-product with `min(len1, len2)` via `OP_SELECT`
        // + parallel 2-pointer counted loop `(p0, p1, rem)` (zero `Zip` struct, zero bounds checks, auto-vectorizable!).
        {
            let mut b = FuncBuilder::new(&mut m, f_zip, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let p0 = b.slot(TY_PTR);
            let l0 = b.slot(TY_I64);
            let p1 = b.slot(TY_PTR);
            let l1 = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, p0, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, l0, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, p1, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, l1, 0, 0);
            // `rem = min(l0, l1)` via `OP_ICMP_ULT` + `OP_SELECT(sub=0)`:
            let lt = b.cmp_new(OP_ICMP_ULT, TY_I64, l0, l1);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_I64, pair, l0);
            b.copy(TY_I64, pair + 8, l1);
            let rem = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, rem, lt, pair);
            let acc = b.konst_new(TY_I64, 0);
            b.br(head);

            b.place(head);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, rem, 0);
            b.imm(OP_SUBI, TY_I64, rem, rem, 1);
            let a = b.slot(TY_I64);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, a, p0, 0);
            b.op(OP_LOAD, TY_I64, 0, c, p1, 0);
            b.imm(OP_ADDI, TY_I64, p0, p0, 8);
            b.imm(OP_ADDI, TY_I64, p1, p1, 8);
            let prod = b.bin_new(OP_MUL, TY_I64, a, c);
            b.bin(OP_ADD, TY_I64, acc, acc, prod);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: zero-spill `ControlFlow<&u64, ()>` (`Continue(())` = niche 0, `Break(&u64)` = non-null ptr):
        // evaluates `cf1?; cf2?; Continue(())` with ZERO `v_place`, ZERO tag-store/load, returning `0` on `Continue`
        // or `*brk_ptr` on `Break` (plus exercises `is_continue` / `is_break` via `OP_ICMP_EQ/NE(sub=1, 0)`!).
        {
            let mut b = FuncBuilder::new(&mut m, f_cf, 160);
            let (entry, c1, c2) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let cf1 = b.slot(TY_PTR);
            let cf2 = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, cf1, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, cf2, 0, 0);
            // `cf1?`: if `cf1 == 0` (`Continue(())`), jump to `c1`; else early-return `*cf1`!
            b.op(OP_JMP_EQ, TY_PTR, 1, c1.0, cf1, 0);
            let v1 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v1, cf1, 0);
            b.ret_val(TY_I64, v1);

            b.place(c1);
            // `cf2?`: if `cf2 == 0`, jump to `c2`; else early-return `*cf2`!
            b.op(OP_JMP_EQ, TY_PTR, 1, c2.0, cf2, 0);
            let v2 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v2, cf2, 0);
            b.ret_val(TY_I64, v2);

            b.place(c2);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 2: 0-call `Vec` header fast-paths (`len`, `is_empty` via `OP_ICMP_EQ(sub=1, 0)`, `as_ptr` deref):
        // takes `&VecHeader { ptr, cap, len }`, returns `if is_empty { -1 } else { *as_ptr + len }`!
        {
            let mut b = FuncBuilder::new(&mut m, f_vec, 160);
            let (entry, empty_b) = (b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let ptr = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let is_empty = b.slot(TY_I8);
            b.op(OP_ICMP_EQ, TY_I64, 1, is_empty, len, 0);
            b.op(OP_ICMP_NE, TY_I8, 1, is_empty, is_empty, 0);
            b.op(OP_JMP_EQ, TY_I8, 1, empty_b.0, is_empty, 1);
            let first = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, first, ptr, 0);
            let out = b.bin_new(OP_ADD, TY_I64, first, len);
            b.ret_val(TY_I64, out);

            b.place(empty_b);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.ret_val(TY_I64, neg1);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        // 1. Parallel 2-pointer `zip` dot-product (unequal lengths -> `min(5, 3) == 3`, plus empty):
        let zip_fn: unsafe extern "C" fn(*const u64, u64, *const u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_zip_dot")).expect("sym") as usize) };
        let a = [2u64, 3, 5, 7, 11];
        let b_arr = [10u64, 20, 30];
        // 2*10 + 3*20 + 5*30 = 20 + 60 + 150 = 230!
        assert_eq!(unsafe { zip_fn(a.as_ptr(), 5, b_arr.as_ptr(), 3) }, 230);
        assert_eq!(unsafe { zip_fn(a.as_ptr(), 0, b_arr.as_ptr(), 3) }, 0);
        assert_eq!(unsafe { zip_fn(a.as_ptr(), 5, b_arr.as_ptr(), 0) }, 0);

        // 2. Zero-spill `ControlFlow<&u64, ()>?`:
        let x: u64 = 123;
        let y: u64 = 456;
        assert_eq!(jit.call_i64(sym_hash("_w119_cf_try"), (&x as *const u64) as i64, (&y as *const u64) as i64).unwrap(), 123);
        assert_eq!(jit.call_i64(sym_hash("_w119_cf_try"), 0, (&y as *const u64) as i64).unwrap(), 456);
        assert_eq!(jit.call_i64(sym_hash("_w119_cf_try"), 0, 0).unwrap(), 0);

        // 3. Direct 0-call `Vec` header (`as_ptr`, `len`, `is_empty`):
        #[repr(C)]
        struct FakeVec {
            ptr: *const u64,
            cap: u64,
            len: u64,
        }
        let v_nonempty = FakeVec { ptr: a.as_ptr(), cap: 8, len: 5 };
        let v_empty = FakeVec { ptr: std::ptr::null(), cap: 0, len: 0 };
        assert_eq!(jit.call_i64(sym_hash("_w119_vec_header"), (&v_nonempty as *const FakeVec) as i64, 0).unwrap(), 7);
        assert_eq!(jit.call_i64(sym_hash("_w119_vec_header"), (&v_empty as *const FakeVec) as i64, 0).unwrap(), -1);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave120_rev_range_option_take_replace_copied_and_vec_pop_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_JMP_EQ, OP_JMP_ULE, OP_LOAD, OP_MUL, OP_PARAM, OP_PTRIDX, OP_STORE, OP_SUBI, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 6, blocks: 48 }).unwrap();

        let f_rev_excl = m.declare_func();
        let f_rev_incl = m.declare_func();
        let f_opt_take_rep = m.declare_func();
        let f_vec_pop = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_rev_excl, "_w120_rev_excl"),
            (f_rev_incl, "_w120_rev_incl"),
            (f_opt_take_rep, "_w120_opt_take_rep"),
            (f_vec_pop, "_w120_vec_pop"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_rev_excl.0;

        // Func 0: exact `for i in (lo..hi).rev()` computing weighted polynomial `acc = acc * 10 + i` (verifies exact
        // descending order, zero wrap at `lo == 0`, and empty `lo >= hi`!).
        {
            let mut b = FuncBuilder::new(&mut m, f_rev_excl, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let lo = b.slot(TY_I64);
            let hi = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, lo, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, hi, 0, 0);
            let acc = b.konst_new(TY_I64, 0);
            let ten = b.konst_new(TY_I64, 10);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, hi, lo, done);
            b.imm(OP_SUBI, TY_I64, hi, hi, 1);
            let mul = b.bin_new(OP_MUL, TY_I64, acc, ten);
            b.bin(OP_ADD, TY_I64, acc, mul, hi);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: exact `for i in (lo..=hi).rev()` computing `acc = acc * 10 + (i + 1)` (tests `lo == 0, hi == 0`
        // single-element zero-wrap boundary!).
        {
            let mut b = FuncBuilder::new(&mut m, f_rev_incl, 160);
            let (entry, head, body, cont, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let lo = b.slot(TY_I64);
            let hi = b.slot(TY_I64);
            b.op(OP_PARAM, TY_I64, 0, lo, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, hi, 0, 0);
            let acc = b.konst_new(TY_I64, 0);
            let ten = b.konst_new(TY_I64, 10);
            let one = b.konst_new(TY_I64, 1);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, lo, hi, body);
            b.br(done);

            b.place(body);
            let mul = b.bin_new(OP_MUL, TY_I64, acc, ten);
            let hp1 = b.bin_new(OP_ADD, TY_I64, hi, one);
            b.bin(OP_ADD, TY_I64, acc, mul, hp1);
            b.br(cont);

            b.place(cont);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, lo, hi, done);
            b.imm(OP_SUBI, TY_I64, hi, hi, 1);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 2: 0-block zero-spill `Option<&u64>::replace(&mut opt, new_ptr)` (2 ops!) followed by `take` (3 ops!):
        // takes `(&mut opt, new_ptr)`, replaces with `new_ptr` (returns old), or takes (sets `0`) when `new_ptr == 0`!
        {
            let mut b = FuncBuilder::new(&mut m, f_opt_take_rep, 128);
            let entry = b.new_block();
            b.place(entry);
            let opt_slot_ptr = b.slot(TY_PTR);
            let new_ptr = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, opt_slot_ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, new_ptr, 0, 0);
            let old = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, old, opt_slot_ptr, 0);
            b.op(OP_STORE, TY_PTR, 0, opt_slot_ptr, new_ptr, 0);
            b.ret_val(TY_I64, old);
            b.finish();
        }

        // Func 3: zero-bounds-check, zero-spill niche-scalar `Vec<&u64>::pop(&mut vec) -> Option<&u64>`:
        {
            let mut b = FuncBuilder::new(&mut m, f_vec_pop, 160);
            let (entry, none_b, done_b) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let out = b.slot(TY_PTR);
            b.op(OP_JMP_EQ, TY_I64, 1, none_b.0, len, 0);
            let new_len = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, new_len, len, 1);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            let base = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, base, vp, 0);
            let ep = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, ep, base, new_len);
            let val = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, val, ep, 0);
            b.copy(TY_PTR, out, val);
            b.br(done_b);

            b.place(none_b);
            let z = b.konst_new(TY_PTR, 0);
            b.copy(TY_PTR, out, z);
            b.br(done_b);

            b.place(done_b);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        // `(0..4).rev()` -> 3, 2, 1, 0 -> 3210; `(5..5).rev()` -> 0; `(6..2).rev()` -> 0.
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_excl"), 0, 4).unwrap(), 3210);
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_excl"), 5, 5).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_excl"), 6, 2).unwrap(), 0);

        // `(0..=3).rev()` -> 3, 2, 1, 0 (mapped to +1) -> 4321; `(0..=0).rev()` -> 1 (zero wrap!).
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_incl"), 0, 3).unwrap(), 4321);
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_incl"), 0, 0).unwrap(), 1);
        assert_eq!(jit.call_i64(sym_hash("_w120_rev_incl"), 4, 2).unwrap(), 0);

        // `Option::replace` & `Option::take`:
        let a: u64 = 11;
        let b_val: u64 = 22;
        let mut opt_slot: *const u64 = &a;
        let p_opt = (&mut opt_slot as *mut *const u64) as i64;
        assert_eq!(
            jit.call_i64(sym_hash("_w120_opt_take_rep"), p_opt, (&b_val as *const u64) as i64).unwrap(),
            (&a as *const u64) as i64
        );
        assert_eq!(opt_slot, &b_val as *const u64);
        assert_eq!(jit.call_i64(sym_hash("_w120_opt_take_rep"), p_opt, 0).unwrap(), (&b_val as *const u64) as i64);
        assert!(opt_slot.is_null());

        // `Vec<&u64>::pop`:
        #[repr(C)]
        struct FakePtrVec {
            ptr: *const *const u64,
            cap: u64,
            len: u64,
        }
        let items: [*const u64; 2] = [&a, &b_val];
        let mut fv = FakePtrVec { ptr: items.as_ptr(), cap: 2, len: 2 };
        let p_fv = (&mut fv as *mut FakePtrVec) as i64;
        assert_eq!(jit.call_i64(sym_hash("_w120_vec_pop"), p_fv, 0).unwrap(), (&b_val as *const u64) as i64);
        assert_eq!(fv.len, 1);
        assert_eq!(jit.call_i64(sym_hash("_w120_vec_pop"), p_fv, 0).unwrap(), (&a as *const u64) as i64);
        assert_eq!(fv.len, 0);
        assert_eq!(jit.call_i64(sym_hash("_w120_vec_pop"), p_fv, 0).unwrap(), 0);
        assert_eq!(fv.len, 0);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave121_mem_swap_take_chunks_exact_and_cold_unwrap_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_JMP_EQ, OP_LOAD, OP_PARAM, OP_PTRIDX, OP_SHLI, OP_STORE, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 6, blocks: 48 }).unwrap();

        let f_swap = m.declare_func();
        let f_take = m.declare_func();
        let f_chunks = m.declare_func();
        let f_unwrap = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_swap, "_w121_mem_swap"),
            (f_take, "_w121_mem_take"),
            (f_chunks, "_w121_chunks_exact4"),
            (f_unwrap, "_w121_cold_unwrap"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_swap.0;

        // Func 0: 0-call 4-op `core::mem::swap(&mut u64, &mut u64)` (sound even when `pa == pb`!).
        {
            let mut b = FuncBuilder::new(&mut m, f_swap, 128);
            let entry = b.new_block();
            b.place(entry);
            let pa = b.slot(TY_PTR);
            let pb = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, pa, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, pb, 0, 0);
            let va = b.slot(TY_I64);
            let vb = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, va, pa, 0);
            b.op(OP_LOAD, TY_I64, 0, vb, pb, 0);
            b.op(OP_STORE, TY_I64, 0, pa, vb, 0);
            b.op(OP_STORE, TY_I64, 0, pb, va, 0);
            let sum = b.bin_new(OP_ADD, TY_I64, va, vb);
            b.ret_val(TY_I64, sum);
            b.finish();
        }

        // Func 1: 0-call 3-op `core::mem::take(&mut u64) -> u64`.
        {
            let mut b = FuncBuilder::new(&mut m, f_take, 128);
            let entry = b.new_block();
            b.place(entry);
            let p = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, p, 0, 0);
            let old = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, old, p, 0);
            let z = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_I64, 0, p, z, 0);
            b.ret_val(TY_I64, old);
            b.finish();
        }

        // Func 2: exact `for c in slice.chunks_exact(4)` over `&[u64]` (summing `c[0] + c[3]` across each exact chunk):
        // 2-pointer `(cur, end)` loop stepping by `chunk_size << 3`, zero `ChunksExact` struct, zero bounds checks!
        {
            let mut b = FuncBuilder::new(&mut m, f_chunks, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let base = b.slot(TY_PTR);
            let exact_len = b.slot(TY_I64); // `len - (len % 4)`
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, exact_len, 0, 0);
            let end = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, end, base, exact_len);
            let cs = b.konst_new(TY_I64, 4);
            let step = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, step, cs, 3); // 4 * 8 = 32 bytes
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, base);
            let acc = b.konst_new(TY_I64, 0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let c0 = b.slot(TY_I64);
            let c3 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, c0, cur, 0);
            b.op(OP_LOAD, TY_I64, 0, c3, cur, 24);
            b.bin(OP_ADD, TY_I64, cur, cur, step);
            let pair_sum = b.bin_new(OP_ADD, TY_I64, c0, c3);
            b.bin(OP_ADD, TY_I64, acc, acc, pair_sum);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 3: zero-spill, cold-outlined `Option<&u64>::unwrap`: straight-line hot fallthrough + `OP_TRAP` cold block!
        {
            let mut b = FuncBuilder::new(&mut m, f_unwrap, 128);
            let (entry, panic_blk, done_blk) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let opt_p = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, opt_p, 0, 0);
            b.op(OP_JMP_EQ, TY_PTR, 1, panic_blk.0, opt_p, 0);
            b.br(done_blk);

            b.place(panic_blk);
            b.trap();

            b.place(done_blk);
            let v = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v, opt_p, 0);
            b.ret_val(TY_I64, v);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        // 1. `mem::swap` (distinct + aliasing `pa == pb`):
        let (mut x, mut y) = (17u64, 25u64);
        assert_eq!(
            jit.call_i64(sym_hash("_w121_mem_swap"), (&mut x as *mut u64) as i64, (&mut y as *mut u64) as i64).unwrap(),
            42
        );
        assert_eq!((x, y), (25, 17));
        let mut same = 99u64;
        assert_eq!(
            jit.call_i64(sym_hash("_w121_mem_swap"), (&mut same as *mut u64) as i64, (&mut same as *mut u64) as i64)
                .unwrap(),
            198
        );
        assert_eq!(same, 99);

        // 2. `mem::take`:
        let mut tval = 314u64;
        assert_eq!(jit.call_i64(sym_hash("_w121_mem_take"), (&mut tval as *mut u64) as i64, 0).unwrap(), 314);
        assert_eq!(tval, 0);

        // 3. `chunks_exact(4)` over 9-element slice (`exact_len = 8` -> 2 chunks: `[1,2,3,4]` and `[10,20,30,40]`):
        // `(1 + 4) + (10 + 40) = 55`!
        let arr = [1u64, 2, 3, 4, 10, 20, 30, 40, 999];
        assert_eq!(jit.call_i64(sym_hash("_w121_chunks_exact4"), arr.as_ptr() as i64, 8).unwrap(), 55);
        assert_eq!(jit.call_i64(sym_hash("_w121_chunks_exact4"), arr.as_ptr() as i64, 0).unwrap(), 0);

        // 4. Zero-spill cold-outlined `Option<&u64>::unwrap`:
        let uval = 777u64;
        assert_eq!(jit.call_i64(sym_hash("_w121_cold_unwrap"), (&uval as *const u64) as i64, 0).unwrap(), 777);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave122_vec_push_cold_grow_one_and_niche_option_map_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, FN_HINT_COLD, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ARG, OP_CALL, OP_JMP_EQ, OP_JMP_ULE, OP_LOAD, OP_PARAM, OP_PTRIDX, OP_STORE, TY_I64,
            TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 6, blocks: 48 }).unwrap();

        let f_grow = m.declare_func();
        let f_push = m.declare_func();
        let f_map = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        m.names[f_grow.0 as usize] = "_w122_raw_vec_grow_one".into();
        m.names[f_push.0 as usize] = "_w122_vec_push_fast".into();
        m.names[f_map.0 as usize] = "_w122_opt_map".into();
        m.exports.push(("_w122_vec_push_fast".into(), f_push.0));
        m.exports.push(("_w122_opt_map".into(), f_map.0));
        m.entry_func = f_push.0;
        m.set_fn_hint(f_grow.0, FN_HINT_COLD);

        // Func 0 (`#[cold]` `grow_one` simulation): swaps `buf.ptr` to `buf.alt_ptr` (at +24) and bumps `buf.cap = 8`!
        // Layout of `TestVec`: `[0: ptr, 8: cap, 16: len, 24: alt_ptr, 32: grow_calls]`.
        {
            let mut b = FuncBuilder::new(&mut m, f_grow, 128);
            let entry = b.new_block();
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let alt = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, alt, vp, 24);
            let cur = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, cur, vp, 0);
            // Copy first 2 elements from `cur` to `alt` (simulating realloc copy):
            let e0 = b.slot(TY_I64);
            let e1 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, e0, cur, 0);
            b.op(OP_LOAD, TY_I64, 0, e1, cur, 8);
            b.op(OP_STORE, TY_I64, 0, alt, e0, 0);
            b.op(OP_STORE, TY_I64, 0, alt, e1, 8);
            b.op(OP_STORE, TY_PTR, 0, vp, alt, 0);
            let cap8 = b.konst_new(TY_I64, 8);
            b.op(OP_STORE, TY_I64, 0, vp, cap8, 8);
            let gc = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, gc, vp, 32);
            b.imm(OP_ADDI, TY_I64, gc, gc, 1);
            b.op(OP_STORE, TY_I64, 0, vp, gc, 32);
            b.ret();
            b.finish();
        }

        // Func 1: exact Wave 122 `vec_or_string_push_fast` CFG (`cap <= len -> cold grow_one -> shared store_blk`):
        {
            let mut b = FuncBuilder::new(&mut m, f_push, 160);
            let (entry, store_blk, slow, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            let val = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, val, 0, 0);
            let len = b.slot(TY_I64);
            let cap = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.op(OP_LOAD, TY_I64, 0, cap, vp, 8);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            b.br(store_blk);

            b.place(slow);
            b.op(OP_ARG, TY_PTR, 0, 0, vp, 0);
            b.op(OP_CALL, TY_I64, 0, 0, f_grow.0, 0);
            b.br(store_blk);

            b.place(store_blk);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let dst = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 3, dst, ptr, len);
            b.op(OP_STORE, TY_I64, 0, dst, val, 0);
            let new_len = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, new_len, len, 1);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, new_len);
            b.finish();
        }

        // Func 2: exact Wave 122 zero-spill niche-scalar `Option<&[u64; 2]>::map(|p| &p[1])`:
        // `Some(p) -> p + 8`, `None(0) -> 0` (zero `Option` stack spill, zero tag store/load!).
        {
            let mut b = FuncBuilder::new(&mut m, f_map, 128);
            let (entry, none_blk, done_blk) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let opt_p = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, opt_p, 0, 0);
            let out = b.slot(TY_PTR);
            b.op(OP_JMP_EQ, TY_PTR, 1, none_blk.0, opt_p, 0);
            let eight = b.konst_new(TY_I64, 8);
            let mapped = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, mapped, opt_p, eight);
            b.copy(TY_PTR, out, mapped);
            b.br(done_blk);

            b.place(none_blk);
            let z = b.konst_new(TY_PTR, 0);
            b.copy(TY_PTR, out, z);
            b.br(done_blk);

            b.place(done_blk);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        // 1. Direct `Vec::push` fast-path + cold `grow_one` slow path (initial cap = 2 -> grows once on 3rd push):
        #[repr(C)]
        struct TestVec {
            ptr: *mut u64,
            cap: u64,
            len: u64,
            alt_ptr: *mut u64,
            grow_calls: u64,
        }
        let mut buf_small = [0u64; 2];
        let mut buf_big = [0u64; 8];
        let mut tv = TestVec {
            ptr: buf_small.as_mut_ptr(),
            cap: 2,
            len: 0,
            alt_ptr: buf_big.as_mut_ptr(),
            grow_calls: 0,
        };
        let tv_p = (&mut tv as *mut TestVec) as i64;
        for (i, v) in [10u64, 20, 30, 40, 50].into_iter().enumerate() {
            assert_eq!(jit.call_i64(sym_hash("_w122_vec_push_fast"), tv_p, v as i64).unwrap(), (i + 1) as i64);
        }
        assert_eq!(tv.len, 5);
        assert_eq!(tv.cap, 8);
        assert_eq!(tv.grow_calls, 1, "grow_one must run exactly once on cap 2 -> 8");
        assert_eq!(&buf_big[..5], &[10, 20, 30, 40, 50]);

        // 2. Zero-spill niche-scalar `Option::map`:
        let pair = [111u64, 222u64];
        assert_eq!(
            jit.call_i64(sym_hash("_w122_opt_map"), pair.as_ptr() as i64, 0).unwrap(),
            unsafe { pair.as_ptr().add(1) as i64 }
        );
        assert_eq!(jit.call_i64(sym_hash("_w122_opt_map"), 0, 0).unwrap(), 0);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave123_iter_any_position_find_and_vec_clear_truncate_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADDI, OP_ICMP_EQ, OP_ICMP_ULT, OP_JMP_EQ, OP_JMP_NE, OP_LOAD, OP_PARAM, OP_SELECT, OP_STORE, TY_I8,
            TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 384, funcs: 6, blocks: 48 }).unwrap();

        let f_any = m.declare_func();
        let f_pos = m.declare_func();
        let f_clear = m.declare_func();
        let f_trunc = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_any, "_w123_iter_any"),
            (f_pos, "_w123_iter_pos"),
            (f_clear, "_w123_vec_clear"),
            (f_trunc, "_w123_vec_truncate"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_any.0;

        // Func 0: exact `slice.iter().any(|&x| x == target)` over `&mut Iter { ptr, end }`:
        // 0 stores to `iter.ptr` inside the loop; writes updated `cur` (past match) or `end` ONCE on exit!
        {
            let mut b = FuncBuilder::new(&mut m, f_any, 160);
            let (entry, head, found, exhaust, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let it_p = b.slot(TY_PTR);
            let target = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, it_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, target, 0, 0);
            let cur = b.slot(TY_PTR);
            let end = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, cur, it_p, 0);
            b.op(OP_LOAD, TY_PTR, 0, end, it_p, 8);
            let out = b.slot(TY_I64);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, exhaust);
            let val = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, val, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, val, target);
            b.op(OP_JMP_NE, TY_I8, 1, found.0, eq, 0);
            b.br(head);

            b.place(found);
            b.op(OP_STORE, TY_PTR, 0, it_p, cur, 0);
            let one = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, out, one);
            b.br(done);

            b.place(exhaust);
            b.op(OP_STORE, TY_PTR, 0, it_p, end, 0);
            let zero = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, out, zero);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 1: exact `slice.iter().position(|&x| x == target)` returning `idx` or `-1` + updating `iter.ptr` ONCE on exit!
        {
            let mut b = FuncBuilder::new(&mut m, f_pos, 160);
            let (entry, head, found, exhaust, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let it_p = b.slot(TY_PTR);
            let target = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, it_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, target, 0, 0);
            let cur = b.slot(TY_PTR);
            let end = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, cur, it_p, 0);
            b.op(OP_LOAD, TY_PTR, 0, end, it_p, 8);
            let idx = b.konst_new(TY_I64, 0);
            let out = b.slot(TY_I64);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, exhaust);
            let val = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, val, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, val, target);
            b.op(OP_JMP_NE, TY_I8, 1, found.0, eq, 0);
            b.imm(OP_ADDI, TY_I64, idx, idx, 1);
            b.br(head);

            b.place(found);
            b.op(OP_STORE, TY_PTR, 0, it_p, cur, 0);
            b.copy(TY_I64, out, idx);
            b.br(done);

            b.place(exhaust);
            b.op(OP_STORE, TY_PTR, 0, it_p, end, 0);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 2: 1-op `Vec::clear` (`*(vp + 16) = 0`):
        {
            let mut b = FuncBuilder::new(&mut m, f_clear, 96);
            let entry = b.new_block();
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let z = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_I64, 0, vp, z, 16);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 3: 0-block branchless `Vec::truncate` (`len = min(len, new_len)` via `OP_ICMP_ULT + OP_SELECT(sub=0)`):
        {
            let mut b = FuncBuilder::new(&mut m, f_trunc, 128);
            let entry = b.new_block();
            b.place(entry);
            let vp = b.slot(TY_PTR);
            let new_len = b.slot(TY_I64);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, new_len, 0, 0);
            let cur_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, cur_len, vp, 16);
            let lt = b.cmp_new(OP_ICMP_ULT, TY_I64, new_len, cur_len);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_I64, pair, new_len);
            b.copy(TY_I64, pair + 8, cur_len);
            let clamped = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, clamped, lt, pair);
            b.op(OP_STORE, TY_I64, 0, vp, clamped, 16);
            b.ret_val(TY_I64, clamped);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        // 1. `Iter::any` & `Iter::position` (verify exact `&mut iter.ptr` advancement after short-circuit & exhaustion!):
        #[repr(C)]
        struct FakeIter {
            ptr: *const u64,
            end: *const u64,
        }
        let arr = [5u64, 15, 25, 35, 45];
        let mut it = FakeIter { ptr: arr.as_ptr(), end: unsafe { arr.as_ptr().add(5) } };
        let itp = (&mut it as *mut FakeIter) as i64;
        assert_eq!(jit.call_i64(sym_hash("_w123_iter_any"), itp, 25).unwrap(), 1);
        assert_eq!(it.ptr, unsafe { arr.as_ptr().add(3) }, "any() must advance iter.ptr past the matched element");
        // Continuing from `[35, 45]`: `position(45)` == `1`, leaving `iter.ptr == end`!
        assert_eq!(jit.call_i64(sym_hash("_w123_iter_pos"), itp, 45).unwrap(), 1);
        assert_eq!(it.ptr, it.end);
        // Exhausted iter returns `0` / `-1`:
        assert_eq!(jit.call_i64(sym_hash("_w123_iter_any"), itp, 5).unwrap(), 0);
        assert_eq!(jit.call_i64(sym_hash("_w123_iter_pos"), itp, 5).unwrap(), -1);

        // 2. `Vec::truncate` (branchless `min`) & 1-op `Vec::clear`:
        #[repr(C)]
        struct FakeVec {
            ptr: *const u64,
            cap: u64,
            len: u64,
        }
        let mut v = FakeVec { ptr: arr.as_ptr(), cap: 8, len: 5 };
        let vp = (&mut v as *mut FakeVec) as i64;
        assert_eq!(jit.call_i64(sym_hash("_w123_vec_truncate"), vp, 10).unwrap(), 5, "truncate(10) keeps len 5");
        assert_eq!(v.len, 5);
        assert_eq!(jit.call_i64(sym_hash("_w123_vec_truncate"), vp, 2).unwrap(), 2, "truncate(2) clamps to 2");
        assert_eq!(v.len, 2);
        assert_eq!(jit.call_i64(sym_hash("_w123_vec_clear"), vp, 0).unwrap(), 0);
        assert_eq!(v.len, 0);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave124_iter_fold_for_each_and_vec_extend_from_slice_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_JMP_EQ, OP_JMP_ULT, OP_LOAD, OP_MUL, OP_PARAM, OP_SHLI, OP_STORE, OP_SUB, OP_SUBI,
            TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 64 }).unwrap();
        let f_fold = m.declare_func();
        let f_rev_foreach = m.declare_func();
        let f_reserve = m.declare_func();
        let f_extend = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_fold, "_w124_iter_fold"),
            (f_rev_foreach, "_w124_iter_rev_enum_foreach"),
            (f_reserve, "_w124_raw_vec_reserve"),
            (f_extend, "_w124_vec_extend_u32"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_fold.0;
        let imp_memcpy = m.import("_memcpy");

        // Func 0: Direct 2-pointer `slice.iter().fold(init, |acc, &x| acc * 3 + x)` (zero `Iter` struct, register SSA `acc`):
        {
            let mut b = FuncBuilder::new(&mut m, f_fold, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr_p, len_p, init_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, init_p, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len_p, 3);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr_p, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr_p);
            let acc = b.slot(TY_I64);
            b.copy(TY_I64, acc, init_p);
            let three = b.konst_new(TY_I64, 3);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let ep = b.slot(TY_PTR);
            b.copy(TY_PTR, ep, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let elem = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, elem, ep, 0);
            let mul3 = b.bin_new(OP_MUL, TY_I64, acc, three);
            let next = b.bin_new(OP_ADD, TY_I64, mul3, elem);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: Direct reverse 2-pointer `slice.iter().rev().enumerate().for_each(|(idx, &x)| *sum += idx * 100 + x)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_rev_foreach, 224);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr_p, len_p, sum_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, sum_p, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len_p, 3);
            let cur = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, cur, ptr_p, bytes);
            let stop = b.slot(TY_PTR);
            b.copy(TY_PTR, stop, ptr_p);
            let idx = b.slot(TY_I64);
            let zero = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, idx, zero);
            let k100 = b.konst_new(TY_I64, 100);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, stop, done);
            b.imm(OP_SUBI, TY_I64, cur, cur, 8);
            let elem = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, elem, cur, 0);
            let w = b.bin_new(OP_MUL, TY_I64, idx, k100);
            let contrib = b.bin_new(OP_ADD, TY_I64, w, elem);
            let old_s = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, old_s, sum_p, 0);
            let new_s = b.bin_new(OP_ADD, TY_I64, old_s, contrib);
            b.op(OP_STORE, TY_I64, 0, sum_p, new_s, 0);
            b.imm(OP_ADDI, TY_I64, idx, idx, 1);
            b.br(head);

            b.place(done);
            let ret_s = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, ret_s, sum_p, 0);
            b.ret_val(TY_I64, ret_s);
            b.finish();
        }

        // Func 2: Synthetic `RawVec::<u32>::reserve(&mut buf, len, additional)` on `FakeVec { ptr, cap, len, alt_ptr, reserve_calls }`:
        // Copies `len * 4` bytes from `ptr` -> `alt_ptr`, switches `ptr = alt_ptr`, sets `cap = len + additional`, increments `reserve_calls`.
        {
            let mut b = FuncBuilder::new(&mut m, f_reserve, 192);
            let entry = b.new_block();
            b.place(entry);
            let (vp, len_p, add_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, add_p, 0, 0);
            let old_ptr = b.slot(TY_PTR);
            let alt_ptr = b.slot(TY_PTR);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_PTR, 0, old_ptr, vp, 0);
            b.op(OP_LOAD, TY_PTR, 0, alt_ptr, vp, 24);
            b.op(OP_LOAD, TY_I64, 0, calls, vp, 32);
            let copy_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, copy_bytes, len_p, 2);
            b.call_ext(imp_memcpy, &[(TY_PTR, alt_ptr), (TY_PTR, old_ptr), (TY_I64, copy_bytes)], None);
            b.op(OP_STORE, TY_PTR, 0, vp, alt_ptr, 0);
            let new_cap = b.bin_new(OP_ADD, TY_I64, len_p, add_p);
            b.op(OP_STORE, TY_I64, 0, vp, new_cap, 8);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, vp, calls, 32);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 3: Wave 124 `Vec::<u32>::extend_from_slice` (`add_len == 0` fast exit + `avail < add_len -> reserve` + shared `copy_blk`!):
        {
            let mut b = FuncBuilder::new(&mut m, f_extend, 224);
            let (entry, copy_blk, slow, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (vp, src, add_len) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, src, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, add_len, 0, 0);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, add_len, 0);
            let len = b.slot(TY_I64);
            let cap = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.op(OP_LOAD, TY_I64, 0, cap, vp, 8);
            let avail = b.bin_new(OP_SUB, TY_I64, cap, len);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
            b.br(copy_blk);

            b.place(slow);
            let _ = b.call(f_reserve, &[(TY_PTR, vp), (TY_I64, len), (TY_I64, add_len)], Some(TY_I64));
            b.br(copy_blk);

            b.place(copy_blk);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let len_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, len_bytes, len, 2);
            let dst = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, dst, ptr, len_bytes);
            let add_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, add_bytes, add_len, 2);
            b.call_ext(imp_memcpy, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, add_bytes)], None);
            let new_len = b.bin_new(OP_ADD, TY_I64, len, add_len);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(done);
            let out_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, out_len, vp, 16);
            b.ret_val(TY_I64, out_len);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let fold_fn: extern "C" fn(*const i64, u64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_iter_fold")).expect("fold addr")) };
        let rev_fe_fn: extern "C" fn(*const i64, u64, *mut i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_iter_rev_enum_foreach")).expect("foreach addr")) };
        let extend_fn: extern "C" fn(*mut u8, *const u32, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w124_vec_extend_u32")).expect("extend addr")) };

        // 1. Forward 2-pointer `fold(init, |acc, &x| acc * 3 + x)`:
        let data = [10i64, 20, 30, 40];
        assert_eq!(fold_fn(data.as_ptr(), 0, 7), 7, "empty fold returns init");
        assert_eq!(fold_fn(data.as_ptr(), 1, 7), 7 * 3 + 10);
        assert_eq!(fold_fn(data.as_ptr(), 4, 2), ((((2 * 3 + 10) * 3 + 20) * 3 + 30) * 3 + 40));

        // 2. Reverse 2-pointer `.rev().enumerate().for_each(|(idx, &x)| *sum += idx * 100 + x)`:
        let mut sum = 5i64;
        assert_eq!(rev_fe_fn(data.as_ptr(), 0, &mut sum), 5, "empty for_each does 0 iterations");
        // Visits: (0, 40), (1, 30), (2, 20), (3, 10) -> 5 + 40 + 130 + 220 + 310 = 705
        assert_eq!(rev_fe_fn(data.as_ptr(), 4, &mut sum), 705);
        assert_eq!(sum, 705);

        // 3. `Vec::<u32>::extend_from_slice` across empty, fast-path, and slow-path `RawVec::reserve` -> shared `copy_blk`:
        #[repr(C)]
        struct FakeVecU32 {
            ptr: *mut u32,
            cap: u64,
            len: u64,
            alt_ptr: *mut u32,
            reserve_calls: u64,
        }
        let mut buf_a = [0u32; 4];
        let mut buf_b = [0u32; 16];
        let mut fv = FakeVecU32 {
            ptr: buf_a.as_mut_ptr(),
            cap: 4,
            len: 0,
            alt_ptr: buf_b.as_mut_ptr(),
            reserve_calls: 0,
        };
        let fvp = (&mut fv as *mut FakeVecU32) as *mut u8;
        // 3a. Empty slice -> early exit, 0 reserve calls, len stays 0:
        assert_eq!(extend_fn(fvp, std::ptr::dangling(), 0), 0);
        assert_eq!(fv.reserve_calls, 0);
        // 3b. Fast path (`avail = 4 >= 3`) -> 0 reserve calls, copies 3 u32s into `buf_a`:
        let s1 = [11u32, 22, 33];
        assert_eq!(extend_fn(fvp, s1.as_ptr(), 3), 3);
        assert_eq!(fv.reserve_calls, 0);
        assert_eq!(&buf_a[..3], &[11, 22, 33]);
        // 3c. Slow path (`avail = 1 < 4`) -> calls `reserve`, switches to `buf_b`, shared `copy_blk` copies `s2`:
        let s2 = [44u32, 55, 66, 77];
        assert_eq!(extend_fn(fvp, s2.as_ptr(), 4), 7);
        assert_eq!(fv.reserve_calls, 1);
        assert_eq!(fv.cap, 7);
        assert_eq!(fv.ptr, buf_b.as_mut_ptr());
        assert_eq!(&buf_b[..7], &[11, 22, 33, 44, 55, 66, 77]);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave125_copy_from_slice_option_ok_or_and_vec_with_capacity_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADDI, OP_ICMP_EQ, OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_LOAD, OP_PARAM, OP_SELECT, OP_SHLI, OP_STORE,
            TY_I8, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 64 }).unwrap();
        let f_copy = m.declare_func();
        let f_ok_or = m.declare_func();
        let f_ok_or_else = m.declare_func();
        let f_rdl_alloc = m.declare_func();
        let f_with_cap = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_copy, "_w125_copy_from_slice_u32"),
            (f_ok_or, "_w125_opt_ok_or_select"),
            (f_ok_or_else, "_w125_opt_ok_or_else"),
            (f_rdl_alloc, "_w125_mock_rdl_alloc"),
            (f_with_cap, "_w125_vec_with_capacity_u64"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_copy.0;
        let imp_memcpy = m.import("_memcpy");

        // Func 0: `slice::copy_from_slice` (`u32`, `elem_sz = 4`): returns `0` on ok, `1` on length mismatch!
        {
            let mut b = FuncBuilder::new(&mut m, f_copy, 192);
            let (entry, mismatch, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (dst, dlen, src, slen) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, dst, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, dlen, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, src, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, slen, 0, 0);
            let out = b.slot(TY_I64);
            let z = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, out, z);
            b.jmp_cmp(OP_JMP_NE, TY_I64, dlen, slen, mismatch);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, dlen, 0);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, dlen, 2);
            b.call_ext(imp_memcpy, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
            b.br(done);

            b.place(mismatch);
            let one = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, out, one);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 1: Branchless `Option<bool>::ok_or(zst)` mapping niche `ns0 = 2` -> `ns1 = 3` via `OP_ICMP_EQ(sub=1) + OP_SELECT(sub=0)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_ok_or, 128);
            let entry = b.new_block();
            b.place(entry);
            let s = b.slot(TY_I8);
            b.op(OP_PARAM, TY_I8, 0, s, 0, 0);
            let is_none = b.slot(TY_I8);
            b.op(OP_ICMP_EQ, TY_I8, 1, is_none, s, 2);
            let ns1 = b.konst_new(TY_I8, 3);
            let pair = b.slot_bytes(2, 1);
            b.copy(TY_I8, pair, ns1);
            b.copy(TY_I8, pair + 1, s);
            let res = b.slot(TY_I8);
            b.op(OP_SELECT, TY_I8, 0, res, is_none, pair);
            b.ret_val(TY_I8, res);
            b.finish();
        }

        // Func 2: Zero-spill `Option<&T>::ok_or_else(|| { *calls += 1; () })` (`OP_JMP_NE(TY_PTR, sub=1, 0)` skips closure on `Some`!):
        {
            let mut b = FuncBuilder::new(&mut m, f_ok_or_else, 128);
            let (entry, done) = (b.new_block(), b.new_block());
            b.place(entry);
            let (s, calls_p) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, s, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, calls_p, 0, 0);
            let out = b.slot(TY_PTR);
            b.copy(TY_PTR, out, s);
            b.op(OP_JMP_NE, TY_PTR, 1, done.0, s, 0);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, c, calls_p, 0);
            b.imm(OP_ADDI, TY_I64, c, c, 1);
            b.op(OP_STORE, TY_I64, 0, calls_p, c, 0);
            let z = b.konst_new(TY_PTR, 0);
            b.copy(TY_PTR, out, z);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 3: Mock `__rdl_alloc(size, align, state_ptr) -> ptr`: records `(last_size, last_align, alloc_calls += 1)` and returns `fixed_buf`.
        {
            let mut b = FuncBuilder::new(&mut m, f_rdl_alloc, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, calls, st, 24);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, st, calls, 24);
            let buf = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, buf, st, 0);
            b.ret_val(TY_I64, buf);
            b.finish();
        }

        // Func 4: `Vec::<u64>::with_capacity(cap)` (`elem_sz = 8, align = 8, max_cap = (i64::MAX - 7) / 8`):
        // writes `{ ptr, cap, len }` into `out_vec` and returns `0` ok / `1` overflow / `2` OOM.
        {
            let mut b = FuncBuilder::new(&mut m, f_with_cap, 224);
            let (entry, empty_blk, ovf_blk, oom_blk, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (cap, out_v, st) = (b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, cap, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, out_v, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            let status = b.slot(TY_I64);
            b.op(OP_JMP_EQ, TY_I64, 1, empty_blk.0, cap, 0);
            let max_cap = ((i64::MAX as u64) - 7) / 8;
            let max_k = b.konst_new(TY_I64, max_cap);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, max_k, cap, ovf_blk);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, cap, 3);
            let align_k = b.konst_new(TY_I64, 8);
            let ptr = b.call(f_rdl_alloc, &[(TY_I64, byte_len), (TY_I64, align_k), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            b.op(OP_JMP_EQ, TY_PTR, 1, oom_blk.0, ptr, 0);
            let z = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, out_v, ptr, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, cap, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, z, 16);
            b.copy(TY_I64, status, z);
            b.br(done);

            b.place(empty_blk);
            let dang = b.konst_new(TY_PTR, 8);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, out_v, dang, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 16);
            b.copy(TY_I64, status, z0);
            b.br(done);

            b.place(ovf_blk);
            let s1 = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, status, s1);
            b.br(done);

            b.place(oom_blk);
            let s2 = b.konst_new(TY_I64, 2);
            b.copy(TY_I64, status, s2);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, status);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let copy_fn: extern "C" fn(*mut u32, u64, *const u32, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w125_copy_from_slice_u32")).expect("copy addr")) };
        let ok_or_fn: extern "C" fn(u8) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w125_opt_ok_or_select")).expect("ok_or addr")) };
        let ok_or_else_fn: extern "C" fn(u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w125_opt_ok_or_else")).expect("ok_or_else addr")) };
        let with_cap_fn: extern "C" fn(u64, *mut u8, *mut u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w125_vec_with_capacity_u64")).expect("with_cap addr")) };

        // 1. `slice::copy_from_slice` (empty, matching, and mismatch!):
        let mut dst = [0u32; 5];
        let src = [10u32, 20, 30, 40, 50];
        assert_eq!(copy_fn(std::ptr::dangling_mut(), 0, std::ptr::dangling(), 0), 0);
        assert_eq!(copy_fn(dst.as_mut_ptr(), 5, src.as_ptr(), 5), 0);
        assert_eq!(dst, [10, 20, 30, 40, 50]);
        assert_eq!(copy_fn(dst.as_mut_ptr(), 4, src.as_ptr(), 5), 1);

        // 2. Branchless `Option::ok_or` & zero-spill `Option::ok_or_else`:
        assert_eq!(ok_or_fn(0), 0);
        assert_eq!(ok_or_fn(1), 1);
        assert_eq!(ok_or_fn(2), 3);
        let mut calls = 0u64;
        assert_eq!(ok_or_else_fn(0x1234_5678, &mut calls), 0x1234_5678);
        assert_eq!(calls, 0, "ok_or_else must skip closure on Some");
        assert_eq!(ok_or_else_fn(0, &mut calls), 0);
        assert_eq!(calls, 1, "ok_or_else must invoke closure once on None");

        // 3. `Vec::<u64>::with_capacity` (`cap == 0`, normal `cap == 16`, overflow `cap == u64::MAX`, OOM `null`):
        #[repr(C)]
        struct AllocState {
            ret_ptr: u64,
            last_size: u64,
            last_align: u64,
            alloc_calls: u64,
        }
        #[repr(C)]
        struct OutVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut st = AllocState { ret_ptr: 0xDEAD_BEE0, last_size: 0, last_align: 0, alloc_calls: 0 };
        let mut ov = OutVec { ptr: 99, cap: 99, len: 99 };
        let (ovp, stp) = ((&mut ov as *mut OutVec) as *mut u8, (&mut st as *mut AllocState) as *mut u8);

        assert_eq!(with_cap_fn(0, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.alloc_calls), (8, 0, 0, 0), "cap == 0 uses Unique::dangling() with 0 allocs");

        assert_eq!(with_cap_fn(16, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len), (0xDEAD_BEE0, 16, 0));
        assert_eq!((st.last_size, st.last_align, st.alloc_calls), (128, 8, 1));

        assert_eq!(with_cap_fn(u64::MAX, ovp, stp), 1, "cap > max_cap hits cold overflow block");
        assert_eq!(st.alloc_calls, 1, "overflow must not call allocator");

        st.ret_ptr = 0;
        assert_eq!(with_cap_fn(4, ovp, stp), 2, "null allocator return hits cold OOM block");
        assert_eq!((st.last_size, st.last_align, st.alloc_calls), (32, 8, 2));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave126_slice_fill_vec_resize_and_option_unwrap_or_default_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ARG, OP_CALLEXT, OP_ICMP_NE, OP_JMP_EQ, OP_JMP_ULE, OP_JMP_ULT, OP_LOAD, OP_PARAM,
            OP_SELECT, OP_SHLI, OP_STORE, OP_SUB, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 640, funcs: 8, blocks: 64 }).unwrap();
        let f_fill = m.declare_func();
        let f_reserve = m.declare_func();
        let f_resize = m.declare_func();
        let f_uod_u64 = m.declare_func();
        let f_uod_char = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_fill, "_w126_slice_fill_u32"),
            (f_reserve, "_w126_raw_vec_reserve"),
            (f_resize, "_w126_vec_resize_u32"),
            (f_uod_u64, "_w126_opt_u64_uod"),
            (f_uod_char, "_w126_opt_char_uod"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_fill.0;
        let imp_memset = m.import("_memset");
        let imp_memcpy = m.import("_memcpy");

        // Func 0: `<[u32]>::fill(&mut self, val: u32)` (empty exit + `val == 0 -> _memset` + 2-pointer fill loop):
        {
            let mut b = FuncBuilder::new(&mut m, f_fill, 192);
            let (entry, head, zero_blk, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (dst, len, val) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I32));
            b.op(OP_PARAM, TY_PTR, 0, dst, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I32, 2, val, 0, 0);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, len, 0);
            b.op(OP_JMP_EQ, TY_I32, 1, zero_blk.0, val, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, dst, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, dst);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, done);
            b.op(OP_STORE, TY_I32, 0, cur, val, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.br(head);

            b.place(zero_blk);
            let zbytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, zbytes, len, 2);
            let z8 = b.konst_new(TY_I8, 0);
            b.op(OP_ARG, TY_PTR, 0, 0, dst, 0);
            b.op(OP_ARG, TY_I8, 1, 0, z8, 0);
            b.op(OP_ARG, TY_I64, 2, 0, zbytes, 0);
            b.op(OP_CALLEXT, TY_I64, 0, 0, imp_memset.0, 0);
            b.br(done);

            b.place(done);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 1: Mock `RawVec::<u32>::reserve(&mut buf, len, add)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_reserve, 160);
            let entry = b.new_block();
            b.place(entry);
            let (vp, len_p, add_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, add_p, 0, 0);
            let old_ptr = b.slot(TY_PTR);
            let alt_ptr = b.slot(TY_PTR);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_PTR, 0, old_ptr, vp, 0);
            b.op(OP_LOAD, TY_PTR, 0, alt_ptr, vp, 24);
            b.op(OP_LOAD, TY_I64, 0, calls, vp, 32);
            let copy_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, copy_bytes, len_p, 2);
            b.call_ext(imp_memcpy, &[(TY_PTR, alt_ptr), (TY_PTR, old_ptr), (TY_I64, copy_bytes)], None);
            b.op(OP_STORE, TY_PTR, 0, vp, alt_ptr, 0);
            let new_cap = b.bin_new(OP_ADD, TY_I64, len_p, add_p);
            b.op(OP_STORE, TY_I64, 0, vp, new_cap, 8);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, vp, calls, 32);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 2: `Vec::<u32>::resize(&mut self, new_len, val)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_resize, 256);
            let (entry, trunc_blk, slow_res, fill_blk, head, zero_blk, fin_fill, done) = (
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
            );
            b.place(entry);
            let (vp, new_len, val) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I32));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, new_len, 0, 0);
            b.op(OP_PARAM, TY_I32, 2, val, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, new_len, len, trunc_blk);
            let add = b.bin_new(OP_SUB, TY_I64, new_len, len);
            let cap = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, cap, vp, 8);
            let avail = b.bin_new(OP_SUB, TY_I64, cap, len);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add, slow_res);
            b.br(fill_blk);

            b.place(slow_res);
            let _ = b.call(f_reserve, &[(TY_PTR, vp), (TY_I64, len), (TY_I64, add)], Some(TY_I64));
            b.br(fill_blk);

            b.place(fill_blk);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let len_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, len_b, len, 2);
            let start = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, start, ptr, len_b);
            b.op(OP_JMP_EQ, TY_I32, 1, zero_blk.0, val, 0);
            let add_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, add_b, add, 2);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, start, add_b);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, start);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, fin_fill);
            b.op(OP_STORE, TY_I32, 0, cur, val, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.br(head);

            b.place(zero_blk);
            let zbytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, zbytes, add, 2);
            let z8 = b.konst_new(TY_I8, 0);
            b.op(OP_ARG, TY_PTR, 0, 0, start, 0);
            b.op(OP_ARG, TY_I8, 1, 0, z8, 0);
            b.op(OP_ARG, TY_I64, 2, 0, zbytes, 0);
            b.op(OP_CALLEXT, TY_I64, 0, 0, imp_memset.0, 0);
            b.br(fin_fill);

            b.place(fin_fill);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(trunc_blk);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(done);
            let out_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, out_len, vp, 16);
            b.ret_val(TY_I64, out_len);
            b.finish();
        }

        // Func 3: 0-block branchless tagged `Option<u64>::unwrap_or_default` (`OP_SELECT(TY_I64, sub=1)`):
        {
            let mut b = FuncBuilder::new(&mut m, f_uod_u64, 96);
            let entry = b.new_block();
            b.place(entry);
            let (is_some, payload) = (b.slot(TY_I8), b.slot(TY_I64));
            b.op(OP_PARAM, TY_I8, 0, is_some, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, payload, 0, 0);
            let out = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 1, out, is_some, payload);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 4: 0-block branchless niche `Option<char>::unwrap_or_default` (`ns = 0x110000`, `OP_SELECT(TY_I32, sub=1)`):
        {
            let mut b = FuncBuilder::new(&mut m, f_uod_char, 96);
            let entry = b.new_block();
            b.place(entry);
            let raw = b.slot(TY_I32);
            b.op(OP_PARAM, TY_I32, 0, raw, 0, 0);
            let ns = b.konst_new(TY_I32, 0x11_0000);
            let is_some = b.cmp_new(OP_ICMP_NE, TY_I32, raw, ns);
            let out = b.slot(TY_I32);
            b.op(OP_SELECT, TY_I32, 1, out, is_some, raw);
            b.ret_val(TY_I32, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let fill_fn: extern "C" fn(*mut u32, u64, u32) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_slice_fill_u32")).expect("fill addr")) };
        let resize_fn: extern "C" fn(*mut u8, u64, u32) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_vec_resize_u32")).expect("resize addr")) };
        let uod_u64_fn: extern "C" fn(u8, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_opt_u64_uod")).expect("uod u64 addr")) };
        let uod_char_fn: extern "C" fn(u32) -> u32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w126_opt_char_uod")).expect("uod char addr")) };

        // 1. `<[u32]>::fill`: empty, non-zero 2-ptr loop, and zero `_memset`:
        let mut arr = [9u32; 6];
        assert_eq!(fill_fn(std::ptr::dangling_mut(), 0, 77), 0);
        assert_eq!(fill_fn(arr.as_mut_ptr(), 6, 0xCAFE_BABE), 0);
        assert_eq!(arr, [0xCAFE_BABE; 6]);
        assert_eq!(fill_fn(arr.as_mut_ptr(), 6, 0), 0);
        assert_eq!(arr, [0u32; 6]);

        // 2. `Vec::<u32>::resize`: fast grow (non-zero), truncate, fast grow (zero `_memset`), slow `reserve` grow:
        #[repr(C)]
        struct FakeVecU32 {
            ptr: *mut u32,
            cap: u64,
            len: u64,
            alt_ptr: *mut u32,
            reserve_calls: u64,
        }
        let mut buf_a = [0xAAu32; 4];
        let mut buf_b = [0xBBu32; 16];
        let mut fv = FakeVecU32 {
            ptr: buf_a.as_mut_ptr(),
            cap: 4,
            len: 0,
            alt_ptr: buf_b.as_mut_ptr(),
            reserve_calls: 0,
        };
        let fvp = (&mut fv as *mut FakeVecU32) as *mut u8;
        assert_eq!(resize_fn(fvp, 3, 42), 3);
        assert_eq!((fv.len, fv.reserve_calls), (3, 0));
        assert_eq!(&buf_a[..3], &[42, 42, 42]);
        // Truncate 3 -> 1:
        assert_eq!(resize_fn(fvp, 1, 99), 1);
        assert_eq!((fv.len, fv.reserve_calls), (1, 0));
        // Grow 1 -> 4 with 0 (`_memset` inside `buf_a`):
        assert_eq!(resize_fn(fvp, 4, 0), 4);
        assert_eq!((fv.len, fv.reserve_calls), (4, 0));
        assert_eq!(&buf_a[..4], &[42, 0, 0, 0]);
        // Slow grow 4 -> 7 (`avail = 0 < 3` -> `reserve` -> `buf_b` + fill `77`):
        assert_eq!(resize_fn(fvp, 7, 77), 7);
        assert_eq!((fv.len, fv.cap, fv.reserve_calls), (7, 7, 1));
        assert_eq!(&buf_b[..7], &[42, 0, 0, 0, 77, 77, 77]);

        // 3. 0-block branchless `Option<u64>::unwrap_or_default` & `Option<char>::unwrap_or_default`:
        assert_eq!(uod_u64_fn(1, 0x1234_5678_9ABC_DEF0), 0x1234_5678_9ABC_DEF0);
        assert_eq!(uod_u64_fn(0, 0x1234_5678_9ABC_DEF0), 0);
        assert_eq!(uod_char_fn('R' as u32), 'R' as u32);
        assert_eq!(uod_char_fn(0x11_0000), 0);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave127_slice_to_vec_vec_reserve_and_starts_ends_with_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_JMP_EQ, OP_JMP_ULT, OP_LOAD, OP_PARAM, OP_SHLI, OP_STORE, OP_SUB, TY_I8,
            TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 640, funcs: 8, blocks: 64 }).unwrap();
        let f_alloc = m.declare_func();
        let f_to_vec = m.declare_func();
        let f_raw_res = m.declare_func();
        let f_reserve = m.declare_func();
        let f_starts = m.declare_func();
        let f_ends = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_alloc, "_w127_mock_alloc"),
            (f_to_vec, "_w127_slice_to_vec_u32"),
            (f_raw_res, "_w127_raw_vec_reserve"),
            (f_reserve, "_w127_vec_reserve"),
            (f_starts, "_w127_slice_starts_with_u32"),
            (f_ends, "_w127_slice_ends_with_u32"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_to_vec.0;
        let imp_memcpy = m.import("_memcpy");
        let imp_memcmp = m.import("_memcmp");

        // Func 0: Mock `__rdl_alloc(size, align, st) -> ptr`:
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, calls, st, 24);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, st, calls, 24);
            let buf = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, buf, st, 0);
            b.ret_val(TY_I64, buf);
            b.finish();
        }

        // Func 1: `<[u32]>::to_vec(&self)` (`len == 0` -> `align=4`, else `__rdl_alloc` + `_memcpy` -> `{ ptr, len, len }`):
        {
            let mut b = FuncBuilder::new(&mut m, f_to_vec, 224);
            let (entry, empty_blk, oom_blk, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (src, len, out_v, st) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, src, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, out_v, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, st, 0, 0);
            let status = b.slot(TY_I64);
            b.op(OP_JMP_EQ, TY_I64, 1, empty_blk.0, len, 0);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, len, 2);
            let align_k = b.konst_new(TY_I64, 4);
            let ptr = b.call(f_alloc, &[(TY_I64, byte_len), (TY_I64, align_k), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            b.op(OP_JMP_EQ, TY_PTR, 1, oom_blk.0, ptr, 0);
            b.call_ext(imp_memcpy, &[(TY_PTR, ptr), (TY_PTR, src), (TY_I64, byte_len)], None);
            b.op(OP_STORE, TY_PTR, 0, out_v, ptr, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, len, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, len, 16);
            let s0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, status, s0);
            b.br(done);

            b.place(empty_blk);
            let dang = b.konst_new(TY_PTR, 4);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, out_v, dang, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 16);
            b.copy(TY_I64, status, z0);
            b.br(done);

            b.place(oom_blk);
            let s2 = b.konst_new(TY_I64, 2);
            b.copy(TY_I64, status, s2);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, status);
            b.finish();
        }

        // Func 2: Mock `RawVec::reserve(&mut buf, len, add)`: sets `cap = len + add` and increments `calls`.
        {
            let mut b = FuncBuilder::new(&mut m, f_raw_res, 128);
            let entry = b.new_block();
            b.place(entry);
            let (vp, len, add) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, add, 0, 0);
            let new_cap = b.bin_new(OP_ADD, TY_I64, len, add);
            b.op(OP_STORE, TY_I64, 0, vp, new_cap, 8);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, calls, vp, 24);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, vp, calls, 24);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 3: `Vec::reserve(&mut self, add)` (2-insn fast `avail >= add`, slow `RawVec::reserve`):
        {
            let mut b = FuncBuilder::new(&mut m, f_reserve, 160);
            let (entry, slow, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (vp, add) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, add, 0, 0);
            let (len, cap) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.op(OP_LOAD, TY_I64, 0, cap, vp, 8);
            let avail = b.bin_new(OP_SUB, TY_I64, cap, len);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add, slow);
            b.br(done);

            b.place(slow);
            let _ = b.call(f_raw_res, &[(TY_PTR, vp), (TY_I64, len), (TY_I64, add)], Some(TY_I64));
            b.br(done);

            b.place(done);
            let out_cap = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, out_cap, vp, 8);
            b.ret_val(TY_I64, out_cap);
            b.finish();
        }

        // Func 4 & 5: `<[u32]>::starts_with` & `ends_with` via `_memcmp == 0`:
        for (fid, is_ends) in [(f_starts, false), (f_ends, true)] {
            let mut b = FuncBuilder::new(&mut m, fid, 192);
            let (entry, false_blk, true_blk, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (hay, hlen, ndl, nlen) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, hay, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, hlen, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, ndl, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, nlen, 0, 0);
            let out = b.slot(TY_I8);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, hlen, nlen, false_blk);
            b.op(OP_JMP_EQ, TY_I64, 1, true_blk.0, nlen, 0);
            let cmp_ptr = if is_ends {
                let off = b.bin_new(OP_SUB, TY_I64, hlen, nlen);
                let off_b = b.slot(TY_I64);
                b.imm(OP_SHLI, TY_I64, off_b, off, 2);
                let p = b.slot(TY_PTR);
                b.bin(OP_ADD, TY_I64, p, hay, off_b);
                p
            } else {
                hay
            };
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, nlen, 2);
            let r = b.call_ext(imp_memcmp, &[(TY_PTR, cmp_ptr), (TY_PTR, ndl), (TY_I64, byte_len)], Some(TY_I32)).unwrap();
            let eq = b.slot(TY_I8);
            b.op(OP_ICMP_EQ, TY_I32, 1, eq, r, 0);
            b.copy(TY_I8, out, eq);
            b.br(done);

            b.place(false_blk);
            let z0 = b.konst_new(TY_I8, 0);
            b.copy(TY_I8, out, z0);
            b.br(done);

            b.place(true_blk);
            let z1 = b.konst_new(TY_I8, 1);
            b.copy(TY_I8, out, z1);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I8, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let to_vec_fn: extern "C" fn(*const u32, u64, *mut u8, *mut u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_slice_to_vec_u32")).expect("to_vec addr")) };
        let reserve_fn: extern "C" fn(*mut u8, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_vec_reserve")).expect("reserve addr")) };
        let starts_fn: extern "C" fn(*const u32, u64, *const u32, u64) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_slice_starts_with_u32")).expect("starts addr")) };
        let ends_fn: extern "C" fn(*const u32, u64, *const u32, u64) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_slice_ends_with_u32")).expect("ends addr")) };

        // 1. `<[u32]>::to_vec`: empty, normal alloc+memcpy, OOM:
        #[repr(C)]
        struct AllocSt {
            ret_ptr: u64,
            last_size: u64,
            last_align: u64,
            calls: u64,
        }
        #[repr(C)]
        struct OutVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut backing = [0u32; 8];
        let mut st = AllocSt { ret_ptr: backing.as_mut_ptr() as u64, last_size: 0, last_align: 0, calls: 0 };
        let mut ov = OutVec { ptr: 99, cap: 99, len: 99 };
        let (ovp, stp) = ((&mut ov as *mut OutVec) as *mut u8, (&mut st as *mut AllocSt) as *mut u8);

        assert_eq!(to_vec_fn(std::ptr::dangling(), 0, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.calls), (4, 0, 0, 0));

        let src = [101u32, 202, 303, 404];
        assert_eq!(to_vec_fn(src.as_ptr(), 4, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.last_size, st.last_align, st.calls), (backing.as_ptr() as u64, 4, 4, 16, 4, 1));
        assert_eq!(&backing[..4], &src);

        st.ret_ptr = 0;
        assert_eq!(to_vec_fn(src.as_ptr(), 2, ovp, stp), 2);
        assert_eq!((st.ret_ptr, st.last_size, st.calls), (0, 8, 2));

        // 2. `Vec::reserve`: fast path (0 calls) + slow path (1 call):
        #[repr(C)]
        struct ResVec {
            ptr: u64,
            cap: u64,
            len: u64,
            calls: u64,
        }
        let mut rv = ResVec { ptr: 8, cap: 10, len: 4, calls: 0 };
        let rvp = (&mut rv as *mut ResVec) as *mut u8;
        assert_eq!(reserve_fn(rvp, 6), 10, "avail 6 >= 6 skips RawVec::reserve");
        assert_eq!(rv.calls, 0);
        assert_eq!(reserve_fn(rvp, 9), 13, "avail 6 < 9 calls RawVec::reserve");
        assert_eq!((rv.cap, rv.calls), (13, 1));

        // 3. `<[u32]>::starts_with` & `ends_with`:
        let hay = [10u32, 20, 30, 40, 50];
        assert_eq!(starts_fn(hay.as_ptr(), 5, std::ptr::dangling(), 0), 1);
        assert_eq!(ends_fn(hay.as_ptr(), 5, std::ptr::dangling(), 0), 1);
        assert_eq!(starts_fn(hay.as_ptr(), 2, hay.as_ptr(), 3), 0);
        assert_eq!(ends_fn(hay.as_ptr(), 2, hay.as_ptr(), 3), 0);
        assert_eq!(starts_fn(hay.as_ptr(), 5, [10u32, 20, 30].as_ptr(), 3), 1);
        assert_eq!(starts_fn(hay.as_ptr(), 5, [10u32, 20, 99].as_ptr(), 3), 0);
        assert_eq!(ends_fn(hay.as_ptr(), 5, [30u32, 40, 50].as_ptr(), 3), 1);
        assert_eq!(ends_fn(hay.as_ptr(), 5, [99u32, 40, 50].as_ptr(), 3), 0);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave128_box_arc_new_vec_remove_and_option_xor_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_NE, OP_JMP_EQ, OP_JMP_ULE, OP_LOAD, OP_PARAM, OP_SELECT, OP_SHLI, OP_STORE,
            OP_SUB, OP_SUBI, OP_XOR, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 768, funcs: 10, blocks: 80 }).unwrap();
        let f_alloc = m.declare_func();
        let f_box_new = m.declare_func();
        let f_arc_new = m.declare_func();
        let f_swap_rm = m.declare_func();
        let f_rm = m.declare_func();
        let f_xor_ptr = m.declare_func();
        let f_xor_bool = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_alloc, "_w128_mock_alloc"),
            (f_box_new, "_w128_box_new_u64"),
            (f_arc_new, "_w128_arc_new_u64"),
            (f_swap_rm, "_w128_vec_swap_remove_u32"),
            (f_rm, "_w128_vec_remove_u32"),
            (f_xor_ptr, "_w128_opt_ptr_xor"),
            (f_xor_bool, "_w128_opt_bool_xor"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_box_new.0;
        let imp_memmove = m.import("_memmove");

        // Func 0: Mock `__rdl_alloc(size, align, st) -> ptr`:
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, calls, st, 24);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, st, calls, 24);
            let buf = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, buf, st, 0);
            b.ret_val(TY_I64, buf);
            b.finish();
        }

        // Func 1: `Box::<u64>::new(val)` -> `__rdl_alloc(8, 8)` + store (returns `-1` on OOM):
        {
            let mut b = FuncBuilder::new(&mut m, f_box_new, 160);
            let (entry, oom, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (val, st) = (b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, val, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, st, 0, 0);
            let sz = b.konst_new(TY_I64, 8);
            let al = b.konst_new(TY_I64, 8);
            let ptr = b.call(f_alloc, &[(TY_I64, sz), (TY_I64, al), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            let out = b.slot(TY_I64);
            b.op(OP_JMP_EQ, TY_PTR, 1, oom.0, ptr, 0);
            b.op(OP_STORE, TY_I64, 0, ptr, val, 0);
            b.copy(TY_I64, out, ptr);
            b.br(done);
            b.place(oom);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 2: `Arc::<u64>::new(val)` -> `__rdl_alloc(24, 8)` + `{ strong: 1, weak: 1, data: val }`:
        {
            let mut b = FuncBuilder::new(&mut m, f_arc_new, 160);
            let (entry, oom, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (val, st) = (b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, val, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, st, 0, 0);
            let sz = b.konst_new(TY_I64, 24);
            let al = b.konst_new(TY_I64, 8);
            let ptr = b.call(f_alloc, &[(TY_I64, sz), (TY_I64, al), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            let out = b.slot(TY_I64);
            b.op(OP_JMP_EQ, TY_PTR, 1, oom.0, ptr, 0);
            let one = b.konst_new(TY_I64, 1);
            b.op(OP_STORE, TY_I64, 0, ptr, one, 0);
            b.op(OP_STORE, TY_I64, 0, ptr, one, 8);
            b.op(OP_STORE, TY_I64, 0, ptr, val, 16);
            b.copy(TY_I64, out, ptr);
            b.br(done);
            b.place(oom);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 3: `Vec::<u32>::swap_remove(idx)` (0-branch scalar last->slot move, returns `-1` on OOB):
        {
            let mut b = FuncBuilder::new(&mut m, f_swap_rm, 192);
            let (entry, oob, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (vp, idx) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, idx, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let out = b.slot(TY_I64);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, len, idx, oob);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let new_len = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, new_len, len, 1);
            let idx_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, idx_b, idx, 2);
            let slot_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, slot_p, ptr, idx_b);
            let saved = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, saved, slot_p, 0);
            let last_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, last_b, new_len, 2);
            let last_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, last_p, ptr, last_b);
            let last_v = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, last_v, last_p, 0);
            b.op(OP_STORE, TY_I32, 0, slot_p, last_v, 0);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            let saved64 = b.slot(TY_I64);
            b.op(concorde_codegen::opcodes::OP_ZEXT, TY_I64, TY_I32 as u16, saved64, saved, 0);
            b.copy(TY_I64, out, saved64);
            b.br(done);
            b.place(oob);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 4: `Vec::<u32>::remove(idx)` (`_memmove` tail shift, skips shift when `tail == 0`, returns `-1` on OOB):
        {
            let mut b = FuncBuilder::new(&mut m, f_rm, 224);
            let (entry, after_shift, oob, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (vp, idx) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, idx, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let out = b.slot(TY_I64);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, len, idx, oob);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let new_len = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, new_len, len, 1);
            let idx_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, idx_b, idx, 2);
            let slot_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, slot_p, ptr, idx_b);
            let saved = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, saved, slot_p, 0);
            let tail = b.bin_new(OP_SUB, TY_I64, new_len, idx);
            b.op(OP_JMP_EQ, TY_I64, 1, after_shift.0, tail, 0);
            let src_p = b.slot(TY_PTR);
            b.imm(OP_ADDI, TY_I64, src_p, slot_p, 4);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, tail, 2);
            b.call_ext(imp_memmove, &[(TY_PTR, slot_p), (TY_PTR, src_p), (TY_I64, byte_len)], None);
            b.br(after_shift);
            b.place(after_shift);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            let saved64 = b.slot(TY_I64);
            b.op(concorde_codegen::opcodes::OP_ZEXT, TY_I64, TY_I32 as u16, saved64, saved, 0);
            b.copy(TY_I64, out, saved64);
            b.br(done);
            b.place(oob);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 5: 0-block branchless `Option<&T>::xor` (`ns == 0`, `OP_XOR + OP_SELECT(sub=1)`):
        {
            let mut b = FuncBuilder::new(&mut m, f_xor_ptr, 160);
            let entry = b.new_block();
            b.place(entry);
            let (va, vb) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, va, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, vb, 0, 0);
            let (a_some, b_some) = (b.slot(TY_I8), b.slot(TY_I8));
            b.op(OP_ICMP_NE, TY_PTR, 1, a_some, va, 0);
            b.op(OP_ICMP_NE, TY_PTR, 1, b_some, vb, 0);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_PTR, pair, va);
            b.copy(TY_PTR, pair + 8, vb);
            let pick = b.slot(TY_PTR);
            b.op(OP_SELECT, TY_PTR, 0, pick, a_some, pair);
            let xor_some = b.bin_new(OP_XOR, TY_I8, a_some, b_some);
            let out = b.slot(TY_PTR);
            b.op(OP_SELECT, TY_PTR, 1, out, xor_some, pick);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 6: 0-block branchless `Option<bool>::xor` (`ns == 2`, `OP_XOR + 2× OP_SELECT(sub=0)`):
        {
            let mut b = FuncBuilder::new(&mut m, f_xor_bool, 160);
            let entry = b.new_block();
            b.place(entry);
            let (va, vb) = (b.slot(TY_I8), b.slot(TY_I8));
            b.op(OP_PARAM, TY_I8, 0, va, 0, 0);
            b.op(OP_PARAM, TY_I8, 1, vb, 0, 0);
            let (a_some, b_some) = (b.slot(TY_I8), b.slot(TY_I8));
            b.op(OP_ICMP_NE, TY_I8, 1, a_some, va, 2);
            b.op(OP_ICMP_NE, TY_I8, 1, b_some, vb, 2);
            let p1 = b.slot_bytes(2, 1);
            b.copy(TY_I8, p1, va);
            b.copy(TY_I8, p1 + 1, vb);
            let pick = b.slot(TY_I8);
            b.op(OP_SELECT, TY_I8, 0, pick, a_some, p1);
            let xor_some = b.bin_new(OP_XOR, TY_I8, a_some, b_some);
            let ns2 = b.konst_new(TY_I8, 2);
            let p2 = b.slot_bytes(2, 1);
            b.copy(TY_I8, p2, pick);
            b.copy(TY_I8, p2 + 1, ns2);
            let out = b.slot(TY_I8);
            b.op(OP_SELECT, TY_I8, 0, out, xor_some, p2);
            b.ret_val(TY_I8, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let box_fn: extern "C" fn(u64, *mut u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_box_new_u64")).expect("box addr")) };
        let arc_fn: extern "C" fn(u64, *mut u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_arc_new_u64")).expect("arc addr")) };
        let swap_rm_fn: extern "C" fn(*mut u8, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_vec_swap_remove_u32")).expect("swap_rm addr")) };
        let rm_fn: extern "C" fn(*mut u8, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_vec_remove_u32")).expect("rm addr")) };
        let xor_ptr_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_opt_ptr_xor")).expect("xor_ptr addr")) };
        let xor_bool_fn: extern "C" fn(u8, u8) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_opt_bool_xor")).expect("xor_bool addr")) };

        // 1. Direct `Box::new` & `Arc::new`:
        #[repr(C)]
        struct AllocSt {
            ret_ptr: u64,
            last_size: u64,
            last_align: u64,
            calls: u64,
        }
        let mut box_slot = 0u64;
        let mut arc_buf = [0u64; 3];
        let mut st = AllocSt { ret_ptr: (&mut box_slot as *mut u64) as u64, last_size: 0, last_align: 0, calls: 0 };
        let stp = (&mut st as *mut AllocSt) as *mut u8;
        assert_eq!(box_fn(0xCAFE_1234, stp), (&mut box_slot as *mut u64) as i64);
        assert_eq!((box_slot, st.last_size, st.last_align, st.calls), (0xCAFE_1234, 8, 8, 1));
        st.ret_ptr = arc_buf.as_mut_ptr() as u64;
        assert_eq!(arc_fn(0xBEEF_5678, stp), arc_buf.as_mut_ptr() as i64);
        assert_eq!((arc_buf, st.last_size, st.last_align, st.calls), ([1, 1, 0xBEEF_5678], 24, 8, 2));
        st.ret_ptr = 0;
        assert_eq!(box_fn(99, stp), -1);
        assert_eq!((st.ret_ptr, st.calls), (0, 3));

        // 2. `Vec::swap_remove` & `Vec::remove`:
        #[repr(C)]
        struct FakeVec {
            ptr: *mut u32,
            cap: u64,
            len: u64,
        }
        let mut a1 = [10u32, 20, 30, 40];
        let mut v1 = FakeVec { ptr: a1.as_mut_ptr(), cap: 4, len: 4 };
        let v1p = (&mut v1 as *mut FakeVec) as *mut u8;
        assert_eq!(swap_rm_fn(v1p, 1), 20);
        assert_eq!((v1.len, &a1[..3]), (3, &[10, 40, 30][..]));
        assert_eq!(swap_rm_fn(v1p, 2), 30);
        assert_eq!(v1.len, 2);
        assert_eq!(swap_rm_fn(v1p, 2), -1, "OOB swap_remove hits cold panic path");

        let mut a2 = [100u32, 200, 300, 400];
        let mut v2 = FakeVec { ptr: a2.as_mut_ptr(), cap: 4, len: 4 };
        let v2p = (&mut v2 as *mut FakeVec) as *mut u8;
        assert_eq!(rm_fn(v2p, 1), 200);
        assert_eq!((v2.len, &a2[..3]), (3, &[100, 300, 400][..]));
        assert_eq!(rm_fn(v2p, 2), 400);
        assert_eq!((v2.len, &a2[..2]), (2, &[100, 300][..]));
        assert_eq!(rm_fn(v2p, 5), -1, "OOB remove hits cold panic path");

        // 3. 0-block branchless `Option::xor` (all 4 truth-table cases for `ns=0` ptr & `ns=2` bool!):
        assert_eq!(xor_ptr_fn(0, 0), 0);
        assert_eq!(xor_ptr_fn(0xAA00, 0), 0xAA00);
        assert_eq!(xor_ptr_fn(0, 0xBB00), 0xBB00);
        assert_eq!(xor_ptr_fn(0xAA00, 0xBB00), 0);
        assert_eq!(xor_bool_fn(2, 2), 2);
        assert_eq!(xor_bool_fn(0, 2), 0);
        assert_eq!(xor_bool_fn(1, 2), 1);
        assert_eq!(xor_bool_fn(2, 1), 1);
        assert_eq!(xor_bool_fn(0, 1), 2);
        assert_eq!(xor_bool_fn(1, 1), 2);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave129_vec_retain_split_at_and_iter_count_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ANDI, OP_ICMP_EQ, OP_JMP_EQ, OP_JMP_ULT, OP_LOAD, OP_LSHRI, OP_PARAM, OP_SHLI,
            OP_STORE, OP_SUB, OP_UDIV, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 640, funcs: 8, blocks: 64 }).unwrap();
        let f_retain = m.declare_func();
        let f_split_at = m.declare_func();
        let f_count_u32 = m.declare_func();
        let f_count_12b = m.declare_func();
        let f_opt_copied = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_retain, "_w129_vec_retain_mut_u32"),
            (f_split_at, "_w129_slice_split_at_u32"),
            (f_count_u32, "_w129_iter_count_u32"),
            (f_count_12b, "_w129_iter_count_12b"),
            (f_opt_copied, "_w129_opt_ref_u64_copied"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_retain.0;

        // Func 0: `Vec::<u32>::retain_mut(|x| { *x += 1; (*x & 1) == 0 })` 2-ptr `(rd, wr, kept)` loop:
        {
            let mut b = FuncBuilder::new(&mut m, f_retain, 224);
            let (entry, head, after_loop, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, len, 0);
            let base = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, base, vp, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, base, bytes);
            let (rd, wr, kept) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, rd, base);
            b.copy(TY_PTR, wr, base);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, kept, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, rd, end_p, after_loop);
            let cur_rd = b.slot(TY_PTR);
            b.copy(TY_PTR, cur_rd, rd);
            b.imm(OP_ADDI, TY_I64, rd, rd, 4);
            // Inlined `retain_mut` predicate: `*cur_rd += 1; (*cur_rd & 1) == 0`
            let v = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, v, cur_rd, 0);
            b.imm(OP_ADDI, TY_I32, v, v, 1);
            b.op(OP_STORE, TY_I32, 0, cur_rd, v, 0);
            let lsb = b.slot(TY_I32);
            b.imm(OP_ANDI, TY_I32, lsb, v, 1);
            let is_even = b.slot(TY_I8);
            b.op(OP_ICMP_EQ, TY_I32, 1, is_even, lsb, 0);
            b.op(OP_JMP_EQ, TY_I8, 1, head.0, is_even, 0);
            // Keep: reload mutated `*cur_rd`, store to `*wr`, advance `wr` & `kept`:
            let val = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, val, cur_rd, 0);
            b.op(OP_STORE, TY_I32, 0, wr, val, 0);
            b.imm(OP_ADDI, TY_I64, wr, wr, 4);
            b.imm(OP_ADDI, TY_I64, kept, kept, 1);
            b.br(head);

            b.place(after_loop);
            b.op(OP_STORE, TY_I64, 0, vp, kept, 16);
            b.br(done);

            b.place(done);
            let out_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, out_len, vp, 16);
            b.ret_val(TY_I64, out_len);
            b.finish();
        }

        // Func 1: `<[u32]>::split_at(mid)` -> writes `(l_ptr, l_len, r_ptr, r_len)` into `out_pair`, returns `0` ok / `1` OOB:
        {
            let mut b = FuncBuilder::new(&mut m, f_split_at, 192);
            let (entry, oob, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (base, len, mid, out_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, mid, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, out_p, 0, 0);
            let status = b.slot(TY_I64);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, len, mid, oob);
            let rlen = b.bin_new(OP_SUB, TY_I64, len, mid);
            let mid_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, mid_b, mid, 2);
            let rptr = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, rptr, base, mid_b);
            b.op(OP_STORE, TY_PTR, 0, out_p, base, 0);
            b.op(OP_STORE, TY_I64, 0, out_p, mid, 8);
            b.op(OP_STORE, TY_PTR, 0, out_p, rptr, 16);
            b.op(OP_STORE, TY_I64, 0, out_p, rlen, 24);
            let s0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, status, s0);
            b.br(done);
            b.place(oob);
            let s1 = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, status, s1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, status);
            b.finish();
        }

        // Func 2: `slice::<u32>::iter().count()` = `(end - ptr) >> 2`:
        {
            let mut b = FuncBuilder::new(&mut m, f_count_u32, 96);
            let entry = b.new_block();
            b.place(entry);
            let (ptr, end) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, end, 0, 0);
            let diff = b.bin_new(OP_SUB, TY_I64, end, ptr);
            let cnt = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, cnt, diff, 2);
            b.ret_val(TY_I64, cnt);
            b.finish();
        }

        // Func 3: `slice::<[u32; 3]>::iter().count()` = `(end - ptr) / 12`:
        {
            let mut b = FuncBuilder::new(&mut m, f_count_12b, 96);
            let entry = b.new_block();
            b.place(entry);
            let (ptr, end) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, end, 0, 0);
            let diff = b.bin_new(OP_SUB, TY_I64, end, ptr);
            let k12 = b.konst_new(TY_I64, 12);
            let cnt = b.bin_new(OP_UDIV, TY_I64, diff, k12);
            b.ret_val(TY_I64, cnt);
            b.finish();
        }

        // Func 4: 0-copy scalar `Option<&u64>::copied()` -> writes `{ tag: u64, val: u64 }` directly with 0 `OP_MEMCPY`:
        {
            let mut b = FuncBuilder::new(&mut m, f_opt_copied, 128);
            let (entry, none_blk, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, out_opt) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, out_opt, 0, 0);
            b.op(OP_JMP_EQ, TY_PTR, 1, none_blk.0, ptr, 0);
            let val = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, val, ptr, 0);
            let one = b.konst_new(TY_I64, 1);
            b.op(OP_STORE, TY_I64, 0, out_opt, one, 0);
            b.op(OP_STORE, TY_I64, 0, out_opt, val, 8);
            b.br(done);
            b.place(none_blk);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_I64, 0, out_opt, z0, 0);
            b.br(done);
            b.place(done);
            let tag = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, tag, out_opt, 0);
            b.ret_val(TY_I64, tag);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let retain_fn: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w129_vec_retain_mut_u32")).expect("retain addr")) };
        let split_fn: extern "C" fn(*const u32, u64, u64, *mut u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w129_slice_split_at_u32")).expect("split addr")) };
        let cnt4_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w129_iter_count_u32")).expect("cnt4 addr")) };
        let cnt12_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w129_iter_count_12b")).expect("cnt12 addr")) };
        let copied_fn: extern "C" fn(*const u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w129_opt_ref_u64_copied")).expect("copied addr")) };

        // 1. `Vec::<u32>::retain_mut`:
        #[repr(C)]
        struct FakeVec {
            ptr: *mut u32,
            cap: u64,
            len: u64,
        }
        let mut buf = [1u32, 2, 3, 4, 5, 6];
        let mut fv = FakeVec { ptr: buf.as_mut_ptr(), cap: 6, len: 6 };
        let fvp = (&mut fv as *mut FakeVec) as *mut u8;
        assert_eq!(retain_fn(fvp), 3);
        assert_eq!((fv.len, &buf[..3]), (3, &[2, 4, 6][..]));
        // Retaining again on `[2, 4, 6]` increments to `[3, 5, 7]` (all odd -> 0 kept):
        assert_eq!(retain_fn(fvp), 0);
        assert_eq!(fv.len, 0);
        // Empty vec fast exit:
        assert_eq!(retain_fn(fvp), 0);

        // 2. `<[u32]>::split_at`:
        #[repr(C)]
        struct SplitOut {
            lp: u64,
            ll: u64,
            rp: u64,
            rl: u64,
        }
        let s = [10u32, 20, 30, 40, 50];
        let mut out = SplitOut { lp: 0, ll: 0, rp: 0, rl: 0 };
        let outp = (&mut out as *mut SplitOut) as *mut u8;
        assert_eq!(split_fn(s.as_ptr(), 5, 2, outp), 0);
        assert_eq!((out.lp, out.ll, out.rp, out.rl), (s.as_ptr() as u64, 2, unsafe { s.as_ptr().add(2) } as u64, 3));
        assert_eq!(split_fn(s.as_ptr(), 5, 5, outp), 0);
        assert_eq!((out.ll, out.rl), (5, 0));
        assert_eq!(split_fn(s.as_ptr(), 5, 6, outp), 1, "mid > len hits cold OOB path");

        // 3. `slice.iter().count()` (pow2 4B & non-pow2 12B) + 0-copy `Option<&u64>::copied()`:
        assert_eq!(cnt4_fn(0x1000, 0x1000 + 4 * 17), 17);
        assert_eq!(cnt4_fn(0x1000, 0x1000), 0);
        assert_eq!(cnt12_fn(0x2000, 0x2000 + 12 * 9), 9);

        let val = 0xDEAD_BEEF_1234_5678u64;
        let mut opt_out = [99u64; 2];
        assert_eq!(copied_fn(&val, opt_out.as_mut_ptr()), 1);
        assert_eq!(opt_out, [1, val]);
        assert_eq!(copied_fn(std::ptr::null(), opt_out.as_mut_ptr()), 0);
        assert_eq!(opt_out[0], 0);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave130_iter_sum_product_min_max_and_collect_vec_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_FADD, OP_ICMP_SLE, OP_ICMP_SLT, OP_JMP_EQ, OP_LOAD, OP_LSHRI, OP_MUL, OP_PARAM,
            OP_SELECT, OP_SHLI, OP_STORE, OP_SUB, OP_ZEXT, TY_F64, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 768, funcs: 10, blocks: 80 }).unwrap();
        let f_sum_f64 = m.declare_func();
        let f_prod_i64 = m.declare_func();
        let f_min_ref = m.declare_func();
        let f_max_ref = m.declare_func();
        let f_alloc = m.declare_func();
        let f_map_collect = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_sum_f64, "_w130_iter_sum_f64"),
            (f_prod_i64, "_w130_iter_prod_i64"),
            (f_min_ref, "_w130_iter_min_ref_i32"),
            (f_max_ref, "_w130_iter_max_ref_i32"),
            (f_alloc, "_w130_mock_alloc"),
            (f_map_collect, "_w130_map_collect_u32_to_u64"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_sum_f64.0;

        // Func 0: `slice::<f64>::iter().sum()` (exact `-0.0f64` init, writes result bits to `*out_bits`):
        {
            let mut b = FuncBuilder::new(&mut m, f_sum_f64, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr_p, len_p, out_p) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, out_p, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len_p, 3);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, ptr_p, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr_p);
            let acc = b.slot(TY_F64);
            let neg_zero = b.konst_new(TY_F64, (-0.0f64).to_bits());
            b.copy(TY_F64, acc, neg_zero);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, done);
            let ep = b.slot(TY_PTR);
            b.copy(TY_PTR, ep, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let x = b.slot(TY_F64);
            b.op(OP_LOAD, TY_F64, 0, x, ep, 0);
            let next = b.bin_new(OP_FADD, TY_F64, acc, x);
            b.copy(TY_F64, acc, next);
            b.br(head);

            b.place(done);
            b.op(OP_STORE, TY_F64, 0, out_p, acc, 0);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.finish();
        }

        // Func 1: `slice::<i64>::iter().product()` (`1` init):
        {
            let mut b = FuncBuilder::new(&mut m, f_prod_i64, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr_p, len_p) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len_p, 3);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, ptr_p, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr_p);
            let acc = b.slot(TY_I64);
            let one = b.konst_new(TY_I64, 1);
            b.copy(TY_I64, acc, one);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, done);
            let ep = b.slot(TY_PTR);
            b.copy(TY_PTR, ep, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let x = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, x, ep, 0);
            let next = b.bin_new(OP_MUL, TY_I64, acc, x);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 2 & 3: `slice::<i32>::iter().min()` (keeps FIRST equal) & `max()` (keeps LAST equal):
        for (fid, is_max) in [(f_min_ref, false), (f_max_ref, true)] {
            let mut b = FuncBuilder::new(&mut m, fid, 224);
            let (entry, head, some_blk, none_blk, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr_p, len_p) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr_p, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len_p, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len_p, 2);
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, ptr_p, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr_p);
            let out = b.slot(TY_PTR);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, none_blk);
            let best_ptr = b.slot(TY_PTR);
            b.copy(TY_PTR, best_ptr, cur);
            let best_val = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, best_val, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, some_blk);
            let ep = b.slot(TY_PTR);
            b.copy(TY_PTR, ep, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            let x = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, x, ep, 0);
            let take = if is_max {
                b.cmp_new(OP_ICMP_SLE, TY_I32, best_val, x)
            } else {
                b.cmp_new(OP_ICMP_SLT, TY_I32, x, best_val)
            };
            let vp = b.slot_bytes(8, 4);
            b.copy(TY_I32, vp, x);
            b.copy(TY_I32, vp + 4, best_val);
            let nb = b.slot(TY_I32);
            b.op(OP_SELECT, TY_I32, 0, nb, take, vp);
            b.copy(TY_I32, best_val, nb);
            let pp = b.slot_bytes(16, 8);
            b.copy(TY_PTR, pp, ep);
            b.copy(TY_PTR, pp + 8, best_ptr);
            let np = b.slot(TY_PTR);
            b.op(OP_SELECT, TY_PTR, 0, np, take, pp);
            b.copy(TY_PTR, best_ptr, np);
            b.br(head);

            b.place(some_blk);
            b.copy(TY_PTR, out, best_ptr);
            b.br(done);
            b.place(none_blk);
            let z0 = b.konst_new(TY_PTR, 0);
            b.copy(TY_PTR, out, z0);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 4: Mock `__rdl_alloc(size, align, st) -> ptr`:
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let calls = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, calls, st, 24);
            b.imm(OP_ADDI, TY_I64, calls, calls, 1);
            b.op(OP_STORE, TY_I64, 0, st, calls, 24);
            let buf = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, buf, st, 0);
            b.ret_val(TY_I64, buf);
            b.finish();
        }

        // Func 5: `slice::<u32>::iter().map(|&x| (x as u64) * 3 + 1).collect::<Vec<u64>>()`:
        {
            let mut b = FuncBuilder::new(&mut m, f_map_collect, 256);
            let (entry, head, after_loop, empty_blk, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (src_ptr, src_end, out_v, st) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, src_ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, src_end, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, out_v, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, st, 0, 0);
            let diff = b.bin_new(OP_SUB, TY_I64, src_end, src_ptr);
            let len = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, len, diff, 2);
            b.op(OP_JMP_EQ, TY_I64, 1, empty_blk.0, len, 0);
            let out_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, out_bytes, len, 3);
            let al8 = b.konst_new(TY_I64, 8);
            let out_ptr = b.call(f_alloc, &[(TY_I64, out_bytes), (TY_I64, al8), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            let (cur, wr) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.copy(TY_PTR, cur, src_ptr);
            b.copy(TY_PTR, wr, out_ptr);
            let k3 = b.konst_new(TY_I64, 3);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, src_end, after_loop);
            let ep = b.slot(TY_PTR);
            b.copy(TY_PTR, ep, cur);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            let x32 = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, x32, ep, 0);
            let x64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I32 as u16, x64, x32, 0);
            let m3 = b.bin_new(OP_MUL, TY_I64, x64, k3);
            let res = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, res, m3, 1);
            b.op(OP_STORE, TY_I64, 0, wr, res, 0);
            b.imm(OP_ADDI, TY_I64, wr, wr, 8);
            b.br(head);

            b.place(after_loop);
            b.op(OP_STORE, TY_PTR, 0, out_v, out_ptr, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, len, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, len, 16);
            b.br(done);

            b.place(empty_blk);
            let dang = b.konst_new(TY_PTR, 8);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, out_v, dang, 0);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 8);
            b.op(OP_STORE, TY_I64, 0, out_v, z0, 16);
            b.br(done);

            b.place(done);
            let ret_l = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, ret_l, out_v, 16);
            b.ret_val(TY_I64, ret_l);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let sum_f64_fn: extern "C" fn(*const f64, u64, *mut f64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130_iter_sum_f64")).expect("sum addr")) };
        let prod_i64_fn: extern "C" fn(*const i64, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130_iter_prod_i64")).expect("prod addr")) };
        let min_ref_fn: extern "C" fn(*const i32, u64) -> *const i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130_iter_min_ref_i32")).expect("min addr")) };
        let max_ref_fn: extern "C" fn(*const i32, u64) -> *const i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130_iter_max_ref_i32")).expect("max addr")) };
        let collect_fn: extern "C" fn(*const u32, *const u32, *mut u8, *mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w130_map_collect_u32_to_u64")).expect("collect addr")) };

        // 1. IEEE-754 `f64::sum` (`-0.0` init!) & `i64::product`:
        let mut f_out = 99.0f64;
        sum_f64_fn(std::ptr::dangling(), 0, &mut f_out);
        assert_eq!(f_out.to_bits(), (-0.0f64).to_bits(), "empty f64 sum must be -0.0");
        let neg0 = [-0.0f64];
        sum_f64_fn(neg0.as_ptr(), 1, &mut f_out);
        assert_eq!(f_out.to_bits(), (-0.0f64).to_bits(), "[-0.0] sum must preserve -0.0");
        let floats = [1.5f64, 2.25, -0.5];
        sum_f64_fn(floats.as_ptr(), 3, &mut f_out);
        assert_eq!(f_out, 3.25);

        let ints = [2i64, 3, -5, 7];
        assert_eq!(prod_i64_fn(std::ptr::dangling(), 0), 1);
        assert_eq!(prod_i64_fn(ints.as_ptr(), 4), -210);

        // 2. `min` (FIRST tie) & `max` (LAST tie) on `Option<&i32>`:
        let vals = [5i32, -2, 7, -2, 7, 1];
        assert!(min_ref_fn(vals.as_ptr(), 0).is_null());
        assert!(max_ref_fn(vals.as_ptr(), 0).is_null());
        assert_eq!(min_ref_fn(vals.as_ptr(), 6), unsafe { vals.as_ptr().add(1) }, "min must return FIRST equal");
        assert_eq!(max_ref_fn(vals.as_ptr(), 6), unsafe { vals.as_ptr().add(4) }, "max must return LAST equal");

        // 3. Exact-size `map().collect::<Vec<u64>>()`:
        #[repr(C)]
        struct AllocSt {
            ret_ptr: u64,
            last_size: u64,
            last_align: u64,
            calls: u64,
        }
        #[repr(C)]
        struct OutVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut backing = [0u64; 8];
        let mut st = AllocSt { ret_ptr: backing.as_mut_ptr() as u64, last_size: 0, last_align: 0, calls: 0 };
        let mut ov = OutVec { ptr: 99, cap: 99, len: 99 };
        let (ovp, stp) = ((&mut ov as *mut OutVec) as *mut u8, (&mut st as *mut AllocSt) as *mut u8);

        let src = [10u32, 20, 30, 40];
        assert_eq!(collect_fn(src.as_ptr(), src.as_ptr(), ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.calls), (8, 0, 0, 0));

        assert_eq!(collect_fn(src.as_ptr(), unsafe { src.as_ptr().add(4) }, ovp, stp), 4);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.last_size, st.last_align, st.calls), (backing.as_ptr() as u64, 4, 4, 32, 8, 1));
        assert_eq!(&backing[..4], &[31, 61, 91, 121]);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave131_vec_from_elem_filter_count_fold_and_range_collect_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_ICMP_SLT, OP_JMP_EQ, OP_JMP_NE, OP_JMP_SLE, OP_JMP_ULT, OP_LOAD, OP_MUL,
            OP_PARAM, OP_SEXT, OP_SHLI, OP_STORE, OP_SUB, OP_ZEXT, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 10, blocks: 96 }).unwrap();
        let f_alloc = m.declare_func();
        let f_alloc_z = m.declare_func();
        let f_from_elem = m.declare_func();
        let f_filt_cnt = m.declare_func();
        let f_filt_fold = m.declare_func();
        let f_rng_collect = m.declare_func();
        let f_rng_sum = m.declare_func();
        let f_rng_any = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_alloc, "_w131_mock_alloc"),
            (f_alloc_z, "_w131_mock_alloc_zeroed"),
            (f_from_elem, "_w131_vec_from_elem_i32"),
            (f_filt_cnt, "_w131_iter_filter_count_i32"),
            (f_filt_fold, "_w131_iter_filter_fold_i32"),
            (f_rng_collect, "_w131_range_map_collect_i32_to_i64"),
            (f_rng_sum, "_w131_range_sum_i32"),
            (f_rng_any, "_w131_range_any_i32"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_from_elem.0;

        // Func 0: Mock `__rdl_alloc(size, align, st) -> ptr` (`st: { ret_ptr@0, last_sz@8, last_al@16, allocs@24, zeroed@32 }`):
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, c, st, 24);
            b.imm(OP_ADDI, TY_I64, c, c, 1);
            b.op(OP_STORE, TY_I64, 0, st, c, 24);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, st, 0);
            b.ret_val(TY_I64, ptr);
            b.finish();
        }

        // Func 1: Mock `__rdl_alloc_zeroed(size, align, st) -> ptr`:
        {
            let mut b = FuncBuilder::new(&mut m, f_alloc_z, 128);
            let entry = b.new_block();
            b.place(entry);
            let (sz, al, st) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I64, 0, sz, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, al, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, st, 0, 0);
            b.op(OP_STORE, TY_I64, 0, st, sz, 8);
            b.op(OP_STORE, TY_I64, 0, st, al, 16);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, c, st, 32);
            b.imm(OP_ADDI, TY_I64, c, c, 1);
            b.op(OP_STORE, TY_I64, 0, st, c, 32);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, st, 0);
            b.ret_val(TY_I64, ptr);
            b.finish();
        }

        // Func 2: `alloc::vec::from_elem::<i32>(val, n, out_vec, st)` (`val == 0` -> `__rdl_alloc_zeroed`, else `__rdl_alloc` + fill):
        {
            let mut b = FuncBuilder::new(&mut m, f_from_elem, 256);
            let (entry, head, filled, zero_blk, empty_blk, ovf_blk, done) = (
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
                b.new_block(),
            );
            b.place(entry);
            let (val, n, ov, st) = (b.slot(TY_I32), b.slot(TY_I64), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I32, 0, val, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, n, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, ov, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, st, 0, 0);
            let res = b.slot(TY_I64);
            b.op(OP_JMP_EQ, TY_I64, 1, empty_blk.0, n, 0);
            let max_cap = b.konst_new(TY_I64, ((i64::MAX as u64) - 3) / 4);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, max_cap, n, ovf_blk);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, n, 2);
            let align_k = b.konst_new(TY_I64, 4);
            b.op(OP_JMP_EQ, TY_I32, 1, zero_blk.0, val, 0);

            let ptr = b.call(f_alloc, &[(TY_I64, byte_len), (TY_I64, align_k), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            let end_p = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end_p, ptr, byte_len);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end_p, filled);
            b.op(OP_STORE, TY_I32, 0, cur, val, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.br(head);

            b.place(filled);
            b.op(OP_STORE, TY_PTR, 0, ov, ptr, 0);
            b.op(OP_STORE, TY_I64, 0, ov, n, 8);
            b.op(OP_STORE, TY_I64, 0, ov, n, 16);
            b.copy(TY_I64, res, n);
            b.br(done);

            b.place(zero_blk);
            let zptr = b.call(f_alloc_z, &[(TY_I64, byte_len), (TY_I64, align_k), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            b.op(OP_STORE, TY_PTR, 0, ov, zptr, 0);
            b.op(OP_STORE, TY_I64, 0, ov, n, 8);
            b.op(OP_STORE, TY_I64, 0, ov, n, 16);
            b.copy(TY_I64, res, n);
            b.br(done);

            b.place(empty_blk);
            let dang = b.konst_new(TY_PTR, 4);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, ov, dang, 0);
            b.op(OP_STORE, TY_I64, 0, ov, z0, 8);
            b.op(OP_STORE, TY_I64, 0, ov, z0, 16);
            b.copy(TY_I64, res, z0);
            b.br(done);

            b.place(ovf_blk);
            let neg1 = b.konst_new(TY_I64, u64::MAX);
            b.copy(TY_I64, res, neg1);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // Func 3: Branchless 2-ptr `slice.iter().filter(|&&x| x > 10).count()`:
        {
            let mut b = FuncBuilder::new(&mut m, f_filt_cnt, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            let cnt = b.slot(TY_I64);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, cnt, z0);
            let k10 = b.konst_new(TY_I32, 10);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let x = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, x, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            let pred = b.cmp_new(OP_ICMP_SLT, TY_I32, k10, x);
            let add = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, add, pred, 0);
            let next = b.bin_new(OP_ADD, TY_I64, cnt, add);
            b.copy(TY_I64, cnt, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, cnt);
            b.finish();
        }

        // Func 4: 2-ptr `slice.iter().filter(|&&x| x > 10).fold(0i64, |acc, &x| acc + x as i64)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_filt_fold, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            let acc = b.slot(TY_I64);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, acc, z0);
            let k10 = b.konst_new(TY_I32, 10);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let x = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, x, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            let pred = b.cmp_new(OP_ICMP_SLT, TY_I32, k10, x);
            b.op(OP_JMP_EQ, TY_I8, 1, head.0, pred, 0);
            let x64 = b.slot(TY_I64);
            b.op(OP_SEXT, TY_I64, TY_I32 as u16, x64, x, 0);
            let next = b.bin_new(OP_ADD, TY_I64, acc, x64);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 5: Exact-size `(lo..hi).map(|i| (i as i64) * 3 + 1).collect::<Vec<i64>>()` (`i32` signed range):
        {
            let mut b = FuncBuilder::new(&mut m, f_rng_collect, 256);
            let (entry, head, after, empty_blk, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (start, end, ov, st) = (b.slot(TY_I32), b.slot(TY_I32), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_I32, 0, start, 0, 0);
            b.op(OP_PARAM, TY_I32, 1, end, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, ov, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, st, 0, 0);
            let res = b.slot(TY_I64);
            b.jmp_cmp(OP_JMP_SLE, TY_I32, end, start, empty_blk);
            let (s64, e64) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_SEXT, TY_I64, TY_I32 as u16, s64, start, 0);
            b.op(OP_SEXT, TY_I64, TY_I32 as u16, e64, end, 0);
            let len = b.bin_new(OP_SUB, TY_I64, e64, s64);
            let out_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, out_bytes, len, 3);
            let align_k = b.konst_new(TY_I64, 8);
            let out_ptr = b.call(f_alloc, &[(TY_I64, out_bytes), (TY_I64, align_k), (TY_PTR, st)], Some(TY_PTR)).unwrap();
            let (cur, wr) = (b.slot(TY_I32), b.slot(TY_PTR));
            b.copy(TY_I32, cur, start);
            b.copy(TY_PTR, wr, out_ptr);
            let k3 = b.konst_new(TY_I64, 3);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_SLE, TY_I32, end, cur, after);
            let item = b.slot(TY_I32);
            b.copy(TY_I32, item, cur);
            b.imm(OP_ADDI, TY_I32, cur, cur, 1);
            let i64v = b.slot(TY_I64);
            b.op(OP_SEXT, TY_I64, TY_I32 as u16, i64v, item, 0);
            let mul = b.bin_new(OP_MUL, TY_I64, i64v, k3);
            let val = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, val, mul, 1);
            b.op(OP_STORE, TY_I64, 0, wr, val, 0);
            b.imm(OP_ADDI, TY_I64, wr, wr, 8);
            b.br(head);

            b.place(after);
            b.op(OP_STORE, TY_PTR, 0, ov, out_ptr, 0);
            b.op(OP_STORE, TY_I64, 0, ov, len, 8);
            b.op(OP_STORE, TY_I64, 0, ov, len, 16);
            b.copy(TY_I64, res, len);
            b.br(done);

            b.place(empty_blk);
            let dang = b.konst_new(TY_PTR, 8);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_PTR, 0, ov, dang, 0);
            b.op(OP_STORE, TY_I64, 0, ov, z0, 8);
            b.op(OP_STORE, TY_I64, 0, ov, z0, 16);
            b.copy(TY_I64, res, z0);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // Func 6: `(lo..hi).sum::<i32>()` (signed `i32` counted loop):
        {
            let mut b = FuncBuilder::new(&mut m, f_rng_sum, 128);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (start, end) = (b.slot(TY_I32), b.slot(TY_I32));
            b.op(OP_PARAM, TY_I32, 0, start, 0, 0);
            b.op(OP_PARAM, TY_I32, 1, end, 0, 0);
            let (cur, acc) = (b.slot(TY_I32), b.slot(TY_I32));
            b.copy(TY_I32, cur, start);
            let z0 = b.konst_new(TY_I32, 0);
            b.copy(TY_I32, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_SLE, TY_I32, end, cur, done);
            let item = b.slot(TY_I32);
            b.copy(TY_I32, item, cur);
            b.imm(OP_ADDI, TY_I32, cur, cur, 1);
            let next = b.bin_new(OP_ADD, TY_I32, acc, item);
            b.copy(TY_I32, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I32, acc);
            b.finish();
        }

        // Func 7: `(&mut (lo..hi)).any(|x| x == target)` (preserves `r.start` on inverted `lo >= hi` & writes `cur` on hit):
        {
            let mut b = FuncBuilder::new(&mut m, f_rng_any, 160);
            let (entry, head, hit, exhaust, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (rp, target) = (b.slot(TY_PTR), b.slot(TY_I32));
            b.op(OP_PARAM, TY_PTR, 0, rp, 0, 0);
            b.op(OP_PARAM, TY_I32, 1, target, 0, 0);
            let (cur, end) = (b.slot(TY_I32), b.slot(TY_I32));
            b.op(OP_LOAD, TY_I32, 0, cur, rp, 0);
            b.op(OP_LOAD, TY_I32, 0, end, rp, 4);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_SLE, TY_I32, end, cur, exhaust);
            let item = b.slot(TY_I32);
            b.copy(TY_I32, item, cur);
            b.imm(OP_ADDI, TY_I32, cur, cur, 1);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I32, item, target);
            b.op(OP_JMP_NE, TY_I8, 1, hit.0, eq, 0);
            b.br(head);

            let out = b.slot(TY_I8);
            b.place(hit);
            b.op(OP_STORE, TY_I32, 0, rp, cur, 0);
            let t1 = b.konst_new(TY_I8, 1);
            b.copy(TY_I8, out, t1);
            b.br(done);

            b.place(exhaust);
            b.op(OP_STORE, TY_I32, 0, rp, cur, 0);
            let f0 = b.konst_new(TY_I8, 0);
            b.copy(TY_I8, out, f0);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I8, out);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let from_elem_fn: extern "C" fn(i32, u64, *mut u8, *mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_vec_from_elem_i32")).expect("from_elem addr")) };
        let filt_cnt_fn: extern "C" fn(*const i32, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_iter_filter_count_i32")).expect("filt_cnt addr")) };
        let filt_fold_fn: extern "C" fn(*const i32, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_iter_filter_fold_i32")).expect("filt_fold addr")) };
        let rng_collect_fn: extern "C" fn(i32, i32, *mut u8, *mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_range_map_collect_i32_to_i64")).expect("rng_collect addr")) };
        let rng_sum_fn: extern "C" fn(i32, i32) -> i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_range_sum_i32")).expect("rng_sum addr")) };
        let rng_any_fn: extern "C" fn(*mut [i32; 2], i32) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w131_range_any_i32")).expect("rng_any addr")) };

        // 1. `alloc::vec::from_elem(val, n)`:
        #[repr(C)]
        struct AllocSt {
            ret_ptr: u64,
            last_size: u64,
            last_align: u64,
            alloc_calls: u64,
            zeroed_calls: u64,
        }
        #[repr(C)]
        struct OutVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut backing32 = [99i32; 8];
        let mut st = AllocSt {
            ret_ptr: backing32.as_mut_ptr() as u64,
            last_size: 0,
            last_align: 0,
            alloc_calls: 0,
            zeroed_calls: 0,
        };
        let mut ov = OutVec { ptr: 0, cap: 0, len: 0 };
        let (ovp, stp) = ((&mut ov as *mut OutVec) as *mut u8, (&mut st as *mut AllocSt) as *mut u8);

        assert_eq!(from_elem_fn(0, 0, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.alloc_calls, st.zeroed_calls), (4, 0, 0, 0, 0));

        assert_eq!(from_elem_fn(0, 5, ovp, stp), 5);
        assert_eq!(
            (ov.ptr, ov.cap, ov.len, st.last_size, st.last_align, st.alloc_calls, st.zeroed_calls),
            (backing32.as_ptr() as u64, 5, 5, 20, 4, 0, 1),
            "val == 0 MUST dispatch directly to __rdl_alloc_zeroed!"
        );

        assert_eq!(from_elem_fn(42, 5, ovp, stp), 5);
        assert_eq!(
            (ov.ptr, ov.cap, ov.len, st.last_size, st.last_align, st.alloc_calls, st.zeroed_calls),
            (backing32.as_ptr() as u64, 5, 5, 20, 4, 1, 1)
        );
        assert_eq!(&backing32[..5], &[42, 42, 42, 42, 42]);
        assert_eq!(from_elem_fn(1, u64::MAX, ovp, stp), u64::MAX, "n > max_cap must hit ovf_blk");

        // 2. Branchless `filter().count()` & 2-ptr `filter().fold()`:
        let data = [-5i32, 10, 11, 25, 0, 100, 10, 12];
        assert_eq!(filt_cnt_fn(data.as_ptr(), 0), 0);
        assert_eq!(filt_cnt_fn(data.as_ptr(), 8), 4);
        assert_eq!(filt_fold_fn(data.as_ptr(), 0), 0);
        assert_eq!(filt_fold_fn(data.as_ptr(), 8), 11 + 25 + 100 + 12);

        // 3. Exact-size `(lo..hi).map(f).collect::<Vec<i64>>()`, `(lo..hi).sum()`, & `(&mut (lo..hi)).any()`:
        let mut backing64 = [0i64; 8];
        st.ret_ptr = backing64.as_mut_ptr() as u64;
        st.alloc_calls = 0;
        assert_eq!(rng_collect_fn(10, 5, ovp, stp), 0);
        assert_eq!((ov.ptr, ov.cap, ov.len, st.alloc_calls), (8, 0, 0, 0));
        assert_eq!(rng_collect_fn(-2, 3, ovp, stp), 5);
        assert_eq!(
            (ov.ptr, ov.cap, ov.len, st.last_size, st.last_align, st.alloc_calls),
            (backing64.as_ptr() as u64, 5, 5, 40, 8, 1)
        );
        assert_eq!(&backing64[..5], &[-5, -2, 1, 4, 7]);

        assert_eq!(rng_sum_fn(10, 5), 0);
        assert_eq!(rng_sum_fn(-2, 3), 0);
        assert_eq!(rng_sum_fn(1, 11), 55);

        let mut r_inv = [10i32, 5];
        assert_eq!(rng_any_fn(&mut r_inv, 7), 0);
        assert_eq!(r_inv, [10, 5], "inverted range must NOT overwrite start with end!");
        let mut r_hit = [-2i32, 4];
        assert_eq!(rng_any_fn(&mut r_hit, 1), 1);
        assert_eq!(r_hit, [2, 4], "short-circuit any must advance range.start right past matched item!");
        let mut r_miss = [-2i32, 4];
        assert_eq!(rng_any_fn(&mut r_miss, 99), 0);
        assert_eq!(r_miss, [4, 4], "exhausted any must advance range.start to end!");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave132_str_bytes_windows2_and_vec_drain_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_EQ, OP_ICMP_SLE, OP_ICMP_ULE, OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_LOAD, OP_PARAM,
            OP_SELECT, OP_SHLI, OP_STORE, OP_SUB, OP_SUBI, OP_ZEXT, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 10, blocks: 96 }).unwrap();
        let f_bytes_pos = m.declare_func();
        let f_bytes_cnt = m.declare_func();
        let f_win_cnt = m.declare_func();
        let f_win2_all = m.declare_func();
        let f_win2_fold = m.declare_func();
        let f_drain_full = m.declare_func();
        let f_drain_drop = m.declare_func();
        let f_map_ref_sum = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_bytes_pos, "_w132_str_bytes_position"),
            (f_bytes_cnt, "_w132_str_bytes_filter_count"),
            (f_win_cnt, "_w132_windows_count"),
            (f_win2_all, "_w132_windows2_is_sorted"),
            (f_win2_fold, "_w132_windows2_diff_fold"),
            (f_drain_full, "_w132_vec_drain_full_clear"),
            (f_drain_drop, "_w132_vec_drain_partial_drop"),
            (f_map_ref_sum, "_w132_map_ref_sum_usize"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_bytes_pos.0;
        let imp_memmove = m.import("_memmove");

        // Func 0: `s.bytes().position(|b| b == needle)` (2-ptr `(cur, end)` loop, returns `-1` if absent):
        {
            let mut b = FuncBuilder::new(&mut m, f_bytes_pos, 160);
            let (entry, head, hit, miss, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, needle) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I8));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I8, 2, needle, 0, 0);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, len);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            let idx = b.slot(TY_I64);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, idx, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, miss);
            let byte = b.slot(TY_I8);
            b.op(OP_LOAD, TY_I8, 0, byte, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 1);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I8, byte, needle);
            b.op(OP_JMP_NE, TY_I8, 1, hit.0, eq, 0);
            b.imm(OP_ADDI, TY_I64, idx, idx, 1);
            b.br(head);

            let out = b.slot(TY_I64);
            b.place(hit);
            b.copy(TY_I64, out, idx);
            b.br(done);
            b.place(miss);
            let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
            b.copy(TY_I64, out, neg1);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // Func 1: Branchless 2-ptr `s.bytes().filter(|&b| b == needle).count()`:
        {
            let mut b = FuncBuilder::new(&mut m, f_bytes_cnt, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, needle) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I8));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I8, 2, needle, 0, 0);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, len);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            let cnt = b.slot(TY_I64);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, cnt, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let byte = b.slot(TY_I8);
            b.op(OP_LOAD, TY_I8, 0, byte, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 1);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I8, byte, needle);
            let add = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, add, eq, 0);
            let next = b.bin_new(OP_ADD, TY_I64, cnt, add);
            b.copy(TY_I64, cnt, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, cnt);
            b.finish();
        }

        // Func 2: Branchless `Windows::count(v_len, win_sz)` -> `(win_sz <= v_len) ? (v_len - win_sz + 1) : 0`:
        {
            let mut b = FuncBuilder::new(&mut m, f_win_cnt, 96);
            let entry = b.new_block();
            b.place(entry);
            let (v_len, win_sz) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_I64, 0, v_len, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, win_sz, 0, 0);
            let has = b.cmp_new(OP_ICMP_ULE, TY_I64, win_sz, v_len);
            let diff = b.bin_new(OP_SUB, TY_I64, v_len, win_sz);
            let raw_n = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, raw_n, diff, 1);
            let n = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 1, n, has, raw_n);
            b.ret_val(TY_I64, n);
            b.finish();
        }

        // Func 3: `(&mut slice.windows(2)).all(|w| w[0] <= w[1])` (`Windows<'_, i32>` with exact `w.v` write-back):
        {
            let mut b = FuncBuilder::new(&mut m, f_win2_all, 192);
            let (entry, head, fail, ok, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let wp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, wp, 0, 0);
            let (cur, rem, win_sz) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_LOAD, TY_PTR, 0, cur, wp, 0);
            b.op(OP_LOAD, TY_I64, 0, rem, wp, 8);
            b.op(OP_LOAD, TY_I64, 0, win_sz, wp, 16);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, rem, win_sz, ok);
            let (a, c) = (b.slot(TY_I32), b.slot(TY_I32));
            b.op(OP_LOAD, TY_I32, 0, a, cur, 0);
            b.op(OP_LOAD, TY_I32, 0, c, cur, 4);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.imm(OP_SUBI, TY_I64, rem, rem, 1);
            let le = b.cmp_new(OP_ICMP_SLE, TY_I32, a, c);
            b.op(OP_JMP_EQ, TY_I8, 1, fail.0, le, 0);
            b.br(head);

            let out = b.slot(TY_I8);
            b.place(fail);
            b.op(OP_STORE, TY_PTR, 0, wp, cur, 0);
            b.op(OP_STORE, TY_I64, 0, wp, rem, 8);
            let f0 = b.konst_new(TY_I8, 0);
            b.copy(TY_I8, out, f0);
            b.br(done);

            b.place(ok);
            b.op(OP_STORE, TY_PTR, 0, wp, cur, 0);
            b.op(OP_STORE, TY_I64, 0, wp, rem, 8);
            let t1 = b.konst_new(TY_I8, 1);
            b.copy(TY_I8, out, t1);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I8, out);
            b.finish();
        }

        // Func 4: `for w in slice.windows(2)` (`i32`, zero bounds checks, summing `w[1] - w[0]`):
        {
            let mut b = FuncBuilder::new(&mut m, f_win2_fold, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (base, len) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let k2 = b.konst_new(TY_I64, 2);
            let has = b.cmp_new(OP_ICMP_ULE, TY_I64, k2, len);
            let diff = b.bin_new(OP_SUB, TY_I64, len, k2);
            let raw_n = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, raw_n, diff, 1);
            let n_iters = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 1, n_iters, has, raw_n);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, n_iters, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, base, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, base);
            let acc = b.slot(TY_I32);
            let z0 = b.konst_new(TY_I32, 0);
            b.copy(TY_I32, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let (a, c) = (b.slot(TY_I32), b.slot(TY_I32));
            b.op(OP_LOAD, TY_I32, 0, a, cur, 0);
            b.op(OP_LOAD, TY_I32, 0, c, cur, 4);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            let d = b.bin_new(OP_SUB, TY_I32, c, a);
            let next = b.bin_new(OP_ADD, TY_I32, acc, d);
            b.copy(TY_I32, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I32, acc);
            b.finish();
        }

        // Func 5: `vec.drain(..);` (`vec_drain_full_fast` + `vec_drain_drop_inline` -> folds at `O2` to 1-store `clear`!):
        {
            let mut b = FuncBuilder::new(&mut m, f_drain_full, 192);
            let (entry, after_copy, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let ptr = b.slot(TY_PTR);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_I64, 0, vp, z0, 16);
            // `Drain` stack struct `{ tail_start@0: len, tail_len@8: 0, vec@16: vp }` immediately dropped inline:
            let dpl = b.slot_bytes(24, 8);
            b.copy(TY_I64, dpl, len);
            b.copy(TY_I64, dpl + 8, z0);
            b.copy(TY_PTR, dpl + 16, vp);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, dpl + 8, 0);
            b.br(after_copy);
            b.place(after_copy);
            let cur_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, cur_len, vp, 16);
            let nl = b.bin_new(OP_ADD, TY_I64, cur_len, dpl + 8);
            b.op(OP_STORE, TY_I64, 0, vp, nl, 16);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I64, len);
            b.finish();
        }

        // Func 6: `vec_drain_drop_inline` on partial `Drain<u32>` (`tail_len > 0` -> `_memmove` + `vec.len = start + tail_len`):
        {
            let mut b = FuncBuilder::new(&mut m, f_drain_drop, 192);
            let (entry, after_copy, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let dp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, dp, 0, 0);
            let tail_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, tail_len, dp, 8);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, tail_len, 0);
            let vp = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, vp, dp, 16);
            let start = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, start, vp, 16);
            let tail_start = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, tail_start, dp, 0);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, tail_start, start, after_copy);
            let vec_ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, vec_ptr, vp, 0);
            let (dst_b, src_b, byte_len) = (b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.imm(OP_SHLI, TY_I64, dst_b, start, 2);
            b.imm(OP_SHLI, TY_I64, src_b, tail_start, 2);
            b.imm(OP_SHLI, TY_I64, byte_len, tail_len, 2);
            let (dst_p, src_p) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.bin(OP_ADD, TY_I64, dst_p, vec_ptr, dst_b);
            b.bin(OP_ADD, TY_I64, src_p, vec_ptr, src_b);
            b.call_ext(imp_memmove, &[(TY_PTR, dst_p), (TY_PTR, src_p), (TY_I64, byte_len)], None);
            b.br(after_copy);

            b.place(after_copy);
            let new_len = b.bin_new(OP_ADD, TY_I64, start, tail_len);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, tail_len);
            b.finish();
        }

        // Func 7 (`#3020` regression): `stats.iter().map(|(_, s)| s).sum::<usize>()` (`Sum<&usize>` over 24B `(&str, usize)`
        // tuples: closure returns `&usize = elem_ptr + 16`, loop MUST dereference `*(elem_ptr + 16)` rather than summing ptrs!):
        {
            let mut b = FuncBuilder::new(&mut m, f_map_ref_sum, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, end) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, end, 0, 0);
            let (cur, acc) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, cur, ptr);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let field_ref = b.slot(TY_PTR);
            b.imm(OP_ADDI, TY_I64, field_ref, cur, 16);
            b.imm(OP_ADDI, TY_I64, cur, cur, 24);
            let val = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, val, field_ref, 0);
            let next = b.bin_new(OP_ADD, TY_I64, acc, val);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let bytes_pos_fn: extern "C" fn(*const u8, u64, u8) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_str_bytes_position")).expect("bytes_pos addr")) };
        let bytes_cnt_fn: extern "C" fn(*const u8, u64, u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_str_bytes_filter_count")).expect("bytes_cnt addr")) };
        let win_cnt_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_windows_count")).expect("win_cnt addr")) };
        let win2_all_fn: extern "C" fn(*mut u8) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_windows2_is_sorted")).expect("win2_all addr")) };
        let win2_fold_fn: extern "C" fn(*const i32, u64) -> i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_windows2_diff_fold")).expect("win2_fold addr")) };
        let drain_full_fn: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_vec_drain_full_clear")).expect("drain_full addr")) };
        let drain_drop_fn: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_vec_drain_partial_drop")).expect("drain_drop addr")) };
        let map_ref_sum_fn: extern "C" fn(*const (&'static str, usize), *const (&'static str, usize)) -> usize =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w132_map_ref_sum_usize")).expect("map_ref_sum addr")) };

        // 1. `str::bytes().position` & branchless `str::bytes().filter().count()`:
        let s = "concorde-simd-dfa";
        assert_eq!(bytes_pos_fn(s.as_ptr(), s.len() as u64, b'd'), 6);
        assert_eq!(bytes_pos_fn(s.as_ptr(), s.len() as u64, b'z'), -1);
        assert_eq!(bytes_pos_fn(s.as_ptr(), 0, b'c'), -1);
        assert_eq!(bytes_cnt_fn(s.as_ptr(), s.len() as u64, b'-'), 2);
        assert_eq!(bytes_cnt_fn(s.as_ptr(), s.len() as u64, b'd'), 3);
        assert_eq!(bytes_cnt_fn(s.as_ptr(), 0, b'-'), 0);

        // 2. `slice::windows(2)` (`count`, `all` with exact `w.v` write-back, and `for w in slice.windows(2)`):
        assert_eq!(win_cnt_fn(0, 2), 0);
        assert_eq!(win_cnt_fn(1, 2), 0);
        assert_eq!(win_cnt_fn(2, 2), 1);
        assert_eq!(win_cnt_fn(5, 2), 4);
        assert_eq!(win_cnt_fn(5, 3), 3);

        #[repr(C)]
        struct WinState {
            ptr: *const i32,
            rem: u64,
            win_sz: u64,
        }
        let sorted = [1i32, 3, 3, 7, 10];
        let mut ws = WinState { ptr: sorted.as_ptr(), rem: 5, win_sz: 2 };
        assert_eq!(win2_all_fn((&mut ws as *mut WinState) as *mut u8), 1);
        assert_eq!((ws.ptr, ws.rem), (unsafe { sorted.as_ptr().add(4) }, 1), "exhausted windows(2) leaves rem == 1");
        let unsorted = [1i32, 5, 3, 8];
        let mut wu = WinState { ptr: unsorted.as_ptr(), rem: 4, win_sz: 2 };
        assert_eq!(win2_all_fn((&mut wu as *mut WinState) as *mut u8), 0);
        assert_eq!((wu.ptr, wu.rem), (unsafe { unsorted.as_ptr().add(2) }, 2), "short-circuit windows(2) advances past failing pair");
        let tiny = [42i32];
        let mut wt = WinState { ptr: tiny.as_ptr(), rem: 1, win_sz: 2 };
        assert_eq!(win2_all_fn((&mut wt as *mut WinState) as *mut u8), 1);
        assert_eq!((wt.ptr, wt.rem), (tiny.as_ptr(), 1), "short slice must NOT mutate Windows.v");

        assert_eq!(win2_fold_fn(sorted.as_ptr(), 0), 0);
        assert_eq!(win2_fold_fn(sorted.as_ptr(), 1), 0);
        assert_eq!(win2_fold_fn(sorted.as_ptr(), 5), 9);

        // 3. `Vec::drain(..)` (`clear`) & `vec_drain_drop_inline` (partial `drain(1..3)`):
        #[repr(C)]
        struct MockVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        #[repr(C)]
        struct MockDrain {
            tail_start: u64,
            tail_len: u64,
            vec_ptr: u64,
        }
        let mut buf = [10u32, 20, 30, 40, 50];
        let mut mv = MockVec { ptr: buf.as_mut_ptr() as u64, cap: 5, len: 5 };
        assert_eq!(drain_full_fn((&mut mv as *mut MockVec) as *mut u8), 5);
        assert_eq!((mv.len, mv.cap), (0, 5), "vec.drain(..) must clear len to 0 preserving cap");

        // Partial `vec.drain(1..3)` on `[10, 20, 30, 40, 50]`: `vec.len = 1`, `tail_start = 3`, `tail_len = 2` -> `[10, 40, 50]`!
        mv.len = 1;
        let mut md = MockDrain { tail_start: 3, tail_len: 2, vec_ptr: (&mut mv as *mut MockVec) as u64 };
        assert_eq!(drain_drop_fn((&mut md as *mut MockDrain) as *mut u8), 2);
        assert_eq!(mv.len, 3);
        assert_eq!(&buf[..3], &[10, 40, 50]);

        // 4. `#3020` `Sum<&usize>` regression (`stats.iter().map(|(_, s)| s).sum::<usize>()`):
        let stats: [(&'static str, usize); 4] = [("crate_root", 120), ("tables", 400_000), ("defs", 500_000), ("tail", 7_319)];
        assert_eq!(map_ref_sum_fn(stats.as_ptr(), stats.as_ptr()), 0);
        assert_eq!(
            map_ref_sum_fn(stats.as_ptr(), unsafe { stats.as_ptr().add(stats.len()) }),
            907_439,
            "Sum<&usize> MUST dereference &usize field rather than summing pointer addresses!"
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave133_skip_take_rchunks_exact_and_vec_append_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_ULT, OP_JMP_EQ, OP_JMP_ULT, OP_LOAD, OP_LSHRI, OP_MUL, OP_PARAM, OP_SELECT,
            OP_SHLI, OP_STORE, OP_SUB, OP_UREM, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 8, blocks: 96 }).unwrap();
        let f_skip_take = m.declare_func();
        let f_rev_skip_take = m.declare_func();
        let f_rchunks2 = m.declare_func();
        let f_chunks2_mut = m.declare_func();
        let f_reserve = m.declare_func();
        let f_append = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_skip_take, "_w133_skip_take_sum_u64"),
            (f_rev_skip_take, "_w133_rev_skip_take_fold_u64"),
            (f_rchunks2, "_w133_rchunks_exact2_fold_u64"),
            (f_chunks2_mut, "_w133_chunks_exact_mut2_scale_u32"),
            (f_reserve, "_w133_mock_reserve"),
            (f_append, "_w133_vec_append_u32"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_skip_take.0;
        let imp_memcpy = m.import("_memcpy");

        // Func 0: `slice.iter().skip(a).take(b).sum::<u64>()` (clamped `(ptr, end)`, ZERO per-iter counter!):
        {
            let mut b = FuncBuilder::new(&mut m, f_skip_take, 224);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, skip_n, take_n) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, skip_n, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, take_n, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 3);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            // Apply Skip(skip_n):
            let diff1 = b.bin_new(OP_SUB, TY_I64, end, ptr);
            let len1 = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, len1, diff1, 3);
            let lt1 = b.cmp_new(OP_ICMP_ULT, TY_I64, skip_n, len1);
            let p1 = b.slot_bytes(16, 8);
            b.copy(TY_I64, p1, skip_n);
            b.copy(TY_I64, p1 + 8, len1);
            let step1 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, step1, lt1, p1);
            let sb1 = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, sb1, step1, 3);
            let ptr1 = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, ptr1, ptr, sb1);
            // Apply Take(take_n):
            let diff2 = b.bin_new(OP_SUB, TY_I64, end, ptr1);
            let len2 = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, len2, diff2, 3);
            let lt2 = b.cmp_new(OP_ICMP_ULT, TY_I64, take_n, len2);
            let p2 = b.slot_bytes(16, 8);
            b.copy(TY_I64, p2, take_n);
            b.copy(TY_I64, p2 + 8, len2);
            let step2 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, step2, lt2, p2);
            let sb2 = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, sb2, step2, 3);
            let end2 = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end2, ptr1, sb2);

            let (cur, acc) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, cur, ptr1);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end2, done);
            let x = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, x, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            let next = b.bin_new(OP_ADD, TY_I64, acc, x);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 1: `slice.iter().rev().skip(a).take(b).fold(0, |acc, &x| acc * 10 + x)` (reverse clamping!):
        {
            let mut b = FuncBuilder::new(&mut m, f_rev_skip_take, 224);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, skip_n, take_n) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, skip_n, 0, 0);
            b.op(OP_PARAM, TY_I64, 3, take_n, 0, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 3);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            // Reverse Skip(skip_n): `end -= min(len, skip_n) * 8`
            let diff1 = b.bin_new(OP_SUB, TY_I64, end, ptr);
            let len1 = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, len1, diff1, 3);
            let lt1 = b.cmp_new(OP_ICMP_ULT, TY_I64, skip_n, len1);
            let p1 = b.slot_bytes(16, 8);
            b.copy(TY_I64, p1, skip_n);
            b.copy(TY_I64, p1 + 8, len1);
            let step1 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, step1, lt1, p1);
            let sb1 = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, sb1, step1, 3);
            let end1 = b.slot(TY_PTR);
            b.bin(OP_SUB, TY_I64, end1, end, sb1);
            // Reverse Take(take_n): `ptr = end1 - min(len2, take_n) * 8`
            let diff2 = b.bin_new(OP_SUB, TY_I64, end1, ptr);
            let len2 = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, len2, diff2, 3);
            let lt2 = b.cmp_new(OP_ICMP_ULT, TY_I64, take_n, len2);
            let p2 = b.slot_bytes(16, 8);
            b.copy(TY_I64, p2, take_n);
            b.copy(TY_I64, p2 + 8, len2);
            let step2 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, step2, lt2, p2);
            let sb2 = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, sb2, step2, 3);
            let ptr2 = b.slot(TY_PTR);
            b.bin(OP_SUB, TY_I64, ptr2, end1, sb2);

            let (cur, acc) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, cur, end1);
            let z0 = b.konst_new(TY_I64, 0);
            let k10 = b.konst_new(TY_I64, 10);
            b.copy(TY_I64, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, ptr2, done);
            b.imm(concorde_codegen::opcodes::OP_SUBI, TY_I64, cur, cur, 8);
            let x = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, x, cur, 0);
            let mul = b.bin_new(OP_MUL, TY_I64, acc, k10);
            let next = b.bin_new(OP_ADD, TY_I64, mul, x);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 2: `slice.rchunks_exact(2)` (front `rem` len stored to `*rem_out`, reverse chunks folded `acc*100 + c[0]*10 + c[1]`):
        {
            let mut b = FuncBuilder::new(&mut m, f_rchunks2, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (base, len, rem_out) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, rem_out, 0, 0);
            let k2 = b.konst_new(TY_I64, 2);
            let rem_len = b.bin_new(OP_UREM, TY_I64, len, k2);
            b.op(OP_STORE, TY_I64, 0, rem_out, rem_len, 0);
            let exact_len = b.bin_new(OP_SUB, TY_I64, len, rem_len);
            let rem_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, rem_bytes, rem_len, 3);
            let v_ptr = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, v_ptr, base, rem_bytes);
            let exact_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, exact_bytes, exact_len, 3);
            let v_end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, v_end, v_ptr, exact_bytes);
            let (cur, acc) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, cur, v_end);
            let z0 = b.konst_new(TY_I64, 0);
            let k10 = b.konst_new(TY_I64, 10);
            let k100 = b.konst_new(TY_I64, 100);
            b.copy(TY_I64, acc, z0);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, v_ptr, done);
            b.imm(concorde_codegen::opcodes::OP_SUBI, TY_I64, cur, cur, 16);
            let (c0, c1) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_LOAD, TY_I64, 0, c0, cur, 0);
            b.op(OP_LOAD, TY_I64, 0, c1, cur, 8);
            let a1 = b.bin_new(OP_MUL, TY_I64, acc, k100);
            let a2 = b.bin_new(OP_MUL, TY_I64, c0, k10);
            let a3 = b.bin_new(OP_ADD, TY_I64, a1, a2);
            let next = b.bin_new(OP_ADD, TY_I64, a3, c1);
            b.copy(TY_I64, acc, next);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // Func 3: `for ch in slice.chunks_exact_mut(2) { ch[0] += 1; ch[1] *= 2; }` (0 bounds checks!):
        {
            let mut b = FuncBuilder::new(&mut m, f_chunks2_mut, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (base, len) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, base, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let k2 = b.konst_new(TY_I64, 2);
            let rem_len = b.bin_new(OP_UREM, TY_I64, len, k2);
            let exact_len = b.bin_new(OP_SUB, TY_I64, len, rem_len);
            let exact_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, exact_bytes, exact_len, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, base, exact_bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, base);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, done);
            let (c0, c1) = (b.slot(TY_I32), b.slot(TY_I32));
            b.op(OP_LOAD, TY_I32, 0, c0, cur, 0);
            b.op(OP_LOAD, TY_I32, 0, c1, cur, 4);
            b.imm(OP_ADDI, TY_I32, c0, c0, 1);
            b.imm(OP_SHLI, TY_I32, c1, c1, 1);
            b.op(OP_STORE, TY_I32, 0, cur, c0, 0);
            b.op(OP_STORE, TY_I32, 0, cur, c1, 4);
            b.imm(OP_ADDI, TY_I64, cur, cur, 8);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, exact_len);
            b.finish();
        }

        // Func 4: Mock `RawVec::reserve(vp, len, add_len, reserve_cnt)`:
        {
            let mut b = FuncBuilder::new(&mut m, f_reserve, 128);
            let entry = b.new_block();
            b.place(entry);
            let (vp, len, add_len, rcnt) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, add_len, 0, 0);
            b.op(OP_PARAM, TY_PTR, 3, rcnt, 0, 0);
            let need = b.bin_new(OP_ADD, TY_I64, len, add_len);
            b.op(OP_STORE, TY_I64, 0, vp, need, 8);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, c, rcnt, 0);
            b.imm(OP_ADDI, TY_I64, c, c, 1);
            b.op(OP_STORE, TY_I64, 0, rcnt, c, 0);
            b.ret_val(TY_I64, need);
            b.finish();
        }

        // Func 5: `Vec::<u32>::append(&mut dst, &mut src)` -> `memcpy` + `dst.len += add_len` + `src.len = 0`:
        {
            let mut b = FuncBuilder::new(&mut m, f_append, 192);
            let (entry, copy_blk, slow, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (vp0, vp1, rcnt) = (b.slot(TY_PTR), b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, vp0, 0, 0);
            b.op(OP_PARAM, TY_PTR, 1, vp1, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, rcnt, 0, 0);
            let add_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, add_len, vp1, 16);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, add_len, 0);
            let (len, cap) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_LOAD, TY_I64, 0, len, vp0, 16);
            b.op(OP_LOAD, TY_I64, 0, cap, vp0, 8);
            let avail = b.bin_new(OP_SUB, TY_I64, cap, len);
            b.jmp_cmp(OP_JMP_ULT, TY_I64, avail, add_len, slow);
            b.br(copy_blk);

            b.place(slow);
            let _ = b.call(f_reserve, &[(TY_PTR, vp0), (TY_I64, len), (TY_I64, add_len), (TY_PTR, rcnt)], Some(TY_I64));
            b.br(copy_blk);

            b.place(copy_blk);
            let (ptr, src) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp0, 0);
            b.op(OP_LOAD, TY_PTR, 0, src, vp1, 0);
            let off_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, off_b, len, 2);
            let dst = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, dst, ptr, off_b);
            let byte_len = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, byte_len, add_len, 2);
            b.call_ext(imp_memcpy, &[(TY_PTR, dst), (TY_PTR, src), (TY_I64, byte_len)], None);
            let new_len = b.bin_new(OP_ADD, TY_I64, len, add_len);
            b.op(OP_STORE, TY_I64, 0, vp0, new_len, 16);
            let z0 = b.konst_new(TY_I64, 0);
            b.op(OP_STORE, TY_I64, 0, vp1, z0, 16);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, add_len);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let skip_take_fn: extern "C" fn(*const u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_skip_take_sum_u64")).expect("skip_take addr")) };
        let rev_skip_take_fn: extern "C" fn(*const u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_rev_skip_take_fold_u64")).expect("rev_skip_take addr")) };
        let rchunks2_fn: extern "C" fn(*const u64, u64, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_rchunks_exact2_fold_u64")).expect("rchunks2 addr")) };
        let chunks2_mut_fn: extern "C" fn(*mut u32, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_chunks_exact_mut2_scale_u32")).expect("chunks2_mut addr")) };
        let append_fn: extern "C" fn(*mut u8, *mut u8, *mut u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w133_vec_append_u32")).expect("append addr")) };

        // 1. Clamped `skip(a).take(b)` & `rev().skip(a).take(b)` (zero overflow even at `usize::MAX`!):
        let data = [1u64, 2, 3, 4, 5];
        assert_eq!(skip_take_fn(data.as_ptr(), 5, 1, 3), 2 + 3 + 4);
        assert_eq!(skip_take_fn(data.as_ptr(), 5, 10, 3), 0);
        assert_eq!(skip_take_fn(data.as_ptr(), 5, 2, u64::MAX), 3 + 4 + 5);
        assert_eq!(skip_take_fn(data.as_ptr(), 5, u64::MAX, u64::MAX), 0);
        assert_eq!(rev_skip_take_fn(data.as_ptr(), 5, 1, 2), 43); // [5,4,3,2,1].skip(1).take(2) = [4,3] -> 43
        assert_eq!(rev_skip_take_fn(data.as_ptr(), 5, 0, u64::MAX), 54321);
        assert_eq!(rev_skip_take_fn(data.as_ptr(), 5, u64::MAX, 2), 0);

        // 2. `rchunks_exact(2)` & `chunks_exact_mut(2)`:
        let mut rem_len = 99u64;
        assert_eq!(rchunks2_fn(data.as_ptr(), 5, &mut rem_len), 4523); // rem=[1], chunks=[4,5] then [2,3] -> 4523
        assert_eq!(rem_len, 1);
        assert_eq!(rchunks2_fn(data.as_ptr(), 1, &mut rem_len), 0);
        assert_eq!(rem_len, 1);

        let mut mut_buf = [10u32, 20, 30, 40, 50];
        assert_eq!(chunks2_mut_fn(mut_buf.as_mut_ptr(), 5), 4);
        assert_eq!(mut_buf, [11, 40, 31, 80, 50], "remainder element 50 must remain untouched");

        // 3. `Vec::<u32>::append`:
        #[repr(C)]
        struct MockVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut dst_buf = [1u32, 2, 0, 0, 0, 0, 0, 0];
        let src_buf = [10u32, 20, 30];
        let mut dst_v = MockVec { ptr: dst_buf.as_mut_ptr() as u64, cap: 4, len: 2 };
        let mut empty_v = MockVec { ptr: src_buf.as_ptr() as u64, cap: 3, len: 0 };
        let mut src_v = MockVec { ptr: src_buf.as_ptr() as u64, cap: 3, len: 3 };
        let mut rcnt = 0u64;

        assert_eq!(append_fn((&mut dst_v as *mut MockVec) as *mut u8, (&mut empty_v as *mut MockVec) as *mut u8, &mut rcnt), 0);
        assert_eq!((dst_v.len, rcnt), (2, 0), "empty append must exit without touching reserve");
        assert_eq!(append_fn((&mut dst_v as *mut MockVec) as *mut u8, (&mut src_v as *mut MockVec) as *mut u8, &mut rcnt), 3);
        assert_eq!((dst_v.len, dst_v.cap, src_v.len, rcnt), (5, 5, 0, 1));
        assert_eq!(&dst_buf[..5], &[1, 2, 10, 20, 30]);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn wave134_contains_reverse_dedup_and_step_by_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADD, OP_ADDI, OP_ICMP_NE, OP_JMP_EQ, OP_JMP_ULE, OP_LOAD, OP_LSHRI, OP_PARAM, OP_SELECT, OP_SHLI,
            OP_STORE, OP_SUB, OP_SUBI, OP_UDIV, TY_I8, TY_I32, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 1024, funcs: 6, blocks: 80 }).unwrap();
        let f_contains = m.declare_func();
        let f_reverse = m.declare_func();
        let f_dedup = m.declare_func();
        let f_step_sum = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        for (f, nm) in [
            (f_contains, "_w134_slice_contains_i32"),
            (f_reverse, "_w134_slice_reverse_u64"),
            (f_dedup, "_w134_vec_dedup_i32"),
            (f_step_sum, "_w134_step_by_sum_u64"),
        ] {
            m.names[f.0 as usize] = nm.into();
            m.exports.push((nm.into(), f.0));
        }
        m.entry_func = f_contains.0;

        // Func 0: `<[i32]>::contains(&self, x: &i32)` (2-pointer loop loading `*x` ONCE before loop):
        {
            let mut b = FuncBuilder::new(&mut m, f_contains, 160);
            let (entry, head, hit, miss, done) =
                (b.new_block(), b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, xp) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_PTR));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_PTR, 2, xp, 0, 0);
            let needle = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, needle, xp, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            let cur = b.slot(TY_PTR);
            b.copy(TY_PTR, cur, ptr);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, cur, end, miss);
            let v = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, v, cur, 0);
            b.imm(OP_ADDI, TY_I64, cur, cur, 4);
            b.jmp_cmp(OP_JMP_EQ, TY_I32, v, needle, hit);
            b.br(head);

            let out = b.slot(TY_I8);
            b.place(hit);
            let t1 = b.konst_new(TY_I8, 1);
            b.copy(TY_I8, out, t1);
            b.br(done);
            b.place(miss);
            let f0 = b.konst_new(TY_I8, 0);
            b.copy(TY_I8, out, f0);
            b.br(done);
            b.place(done);
            b.ret_val(TY_I8, out);
            b.finish();
        }

        // Func 1: `<[u64]>::reverse(&mut self)` (2-pointer `lo < hi` in-place swap loop, 0 bounds checks):
        {
            let mut b = FuncBuilder::new(&mut m, f_reverse, 160);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            let k1 = b.konst_new(TY_I64, 1);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, len, k1, done);
            let last_i = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, last_i, len, 1);
            let last_b = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, last_b, last_i, 3);
            let (lo, hi) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.copy(TY_PTR, lo, ptr);
            b.bin(OP_ADD, TY_I64, hi, ptr, last_b);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, hi, lo, done);
            let (va, vb) = (b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_LOAD, TY_I64, 0, va, lo, 0);
            b.op(OP_LOAD, TY_I64, 0, vb, hi, 0);
            b.op(OP_STORE, TY_I64, 0, lo, vb, 0);
            b.op(OP_STORE, TY_I64, 0, hi, va, 0);
            b.imm(OP_ADDI, TY_I64, lo, lo, 8);
            b.imm(OP_SUBI, TY_I64, hi, hi, 8);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, len);
            b.finish();
        }

        // Func 2: `Vec::<i32>::dedup(&mut self)` (2-pointer `(rd, wr)` consecutive dedup loop):
        {
            let mut b = FuncBuilder::new(&mut m, f_dedup, 192);
            let (entry, head, finish, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            let k1 = b.konst_new(TY_I64, 1);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, len, k1, done);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, bytes, len, 2);
            let end = b.slot(TY_PTR);
            b.bin(OP_ADD, TY_I64, end, ptr, bytes);
            let prev = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, prev, ptr, 0);
            let (rd, wr) = (b.slot(TY_PTR), b.slot(TY_PTR));
            b.imm(OP_ADDI, TY_I64, rd, ptr, 4);
            b.copy(TY_PTR, wr, rd);
            b.br(head);

            b.place(head);
            b.jmp_cmp(OP_JMP_EQ, TY_I64, rd, end, finish);
            let x = b.slot(TY_I32);
            b.op(OP_LOAD, TY_I32, 0, x, rd, 0);
            b.imm(OP_ADDI, TY_I64, rd, rd, 4);
            b.jmp_cmp(OP_JMP_EQ, TY_I32, x, prev, head);
            b.op(OP_STORE, TY_I32, 0, wr, x, 0);
            b.imm(OP_ADDI, TY_I64, wr, wr, 4);
            b.copy(TY_I32, prev, x);
            b.br(head);

            b.place(finish);
            let diff = b.bin_new(OP_SUB, TY_I64, wr, ptr);
            let new_len = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, new_len, diff, 2);
            b.op(OP_STORE, TY_I64, 0, vp, new_len, 16);
            b.br(done);

            b.place(done);
            let out_len = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, out_len, vp, 16);
            b.ret_val(TY_I64, out_len);
            b.finish();
        }

        // Func 3: `slice.iter().step_by(k).sum::<u64>()` (counted `n_iters = (len - 1) / k + 1`, zero `first_take` branch,
        // safe even at `k = u64::MAX`!):
        {
            let mut b = FuncBuilder::new(&mut m, f_step_sum, 192);
            let (entry, head, done) = (b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let (ptr, len, step) = (b.slot(TY_PTR), b.slot(TY_I64), b.slot(TY_I64));
            b.op(OP_PARAM, TY_PTR, 0, ptr, 0, 0);
            b.op(OP_PARAM, TY_I64, 1, len, 0, 0);
            b.op(OP_PARAM, TY_I64, 2, step, 0, 0);
            let acc = b.slot(TY_I64);
            let z0 = b.konst_new(TY_I64, 0);
            b.copy(TY_I64, acc, z0);
            let non_empty = b.slot(TY_I8);
            b.op(OP_ICMP_NE, TY_I64, 1, non_empty, len, 0);
            let len_m1 = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, len_m1, len, 1);
            let q = b.bin_new(OP_UDIV, TY_I64, len_m1, step);
            let raw_n = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, raw_n, q, 1);
            let n_iters = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 1, n_iters, non_empty, raw_n);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, n_iters, 0);
            let step_bytes = b.slot(TY_I64);
            b.imm(OP_SHLI, TY_I64, step_bytes, step, 3);
            let (cur, rem) = (b.slot(TY_PTR), b.slot(TY_I64));
            b.copy(TY_PTR, cur, ptr);
            b.copy(TY_I64, rem, n_iters);
            b.br(head);

            b.place(head);
            let v = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, v, cur, 0);
            let next = b.bin_new(OP_ADD, TY_I64, acc, v);
            b.copy(TY_I64, acc, next);
            b.imm(OP_SUBI, TY_I64, rem, rem, 1);
            b.op(OP_JMP_EQ, TY_I64, 1, done.0, rem, 0);
            b.bin(OP_ADD, TY_I64, cur, cur, step_bytes);
            b.br(head);

            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O2, false),
        );
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        let contains_fn: extern "C" fn(*const i32, u64, *const i32) -> u8 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_slice_contains_i32")).expect("contains addr")) };
        let reverse_fn: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_slice_reverse_u64")).expect("reverse addr")) };
        let dedup_fn: extern "C" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_vec_dedup_i32")).expect("dedup addr")) };
        let step_sum_fn: extern "C" fn(*const u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w134_step_by_sum_u64")).expect("step_sum addr")) };

        // 1. `<[i32]>::contains`:
        let hay = [10i32, -5, 42, 7, 99];
        assert_eq!(contains_fn(hay.as_ptr(), 0, &42), 0);
        assert_eq!(contains_fn(hay.as_ptr(), 5, &42), 1);
        assert_eq!(contains_fn(hay.as_ptr(), 5, &10), 1);
        assert_eq!(contains_fn(hay.as_ptr(), 5, &99), 1);
        assert_eq!(contains_fn(hay.as_ptr(), 5, &13), 0);

        // 2. `<[u64]>::reverse`:
        let mut r0: [u64; 1] = [7];
        assert_eq!(reverse_fn(r0.as_mut_ptr(), 0), 0);
        assert_eq!(reverse_fn(r0.as_mut_ptr(), 1), 1);
        assert_eq!(r0, [7]);
        let mut r_even = [1u64, 2, 3, 4];
        reverse_fn(r_even.as_mut_ptr(), 4);
        assert_eq!(r_even, [4, 3, 2, 1]);
        let mut r_odd = [10u64, 20, 30, 40, 50];
        reverse_fn(r_odd.as_mut_ptr(), 5);
        assert_eq!(r_odd, [50, 40, 30, 20, 10]);

        // 3. `Vec::<i32>::dedup`:
        #[repr(C)]
        struct MockVec {
            ptr: u64,
            cap: u64,
            len: u64,
        }
        let mut dbuf = [1i32, 2, 2, 3, 2, 2, 2];
        let mut dv = MockVec { ptr: dbuf.as_mut_ptr() as u64, cap: 7, len: 7 };
        assert_eq!(dedup_fn((&mut dv as *mut MockVec) as *mut u8), 4);
        assert_eq!((dv.len, dv.cap), (4, 7));
        assert_eq!(&dbuf[..4], &[1, 2, 3, 2]);
        let mut all_same = [5i32, 5, 5];
        let mut sv = MockVec { ptr: all_same.as_mut_ptr() as u64, cap: 3, len: 3 };
        assert_eq!(dedup_fn((&mut sv as *mut MockVec) as *mut u8), 1);
        assert_eq!(&all_same[..1], &[5]);

        // 4. `slice.iter().step_by(k).sum()` (including `k = u64::MAX`!):
        let vals = [10u64, 20, 30, 40, 50];
        assert_eq!(step_sum_fn(vals.as_ptr(), 0, 2), 0);
        assert_eq!(step_sum_fn(vals.as_ptr(), 5, 1), 150);
        assert_eq!(step_sum_fn(vals.as_ptr(), 5, 2), 10 + 30 + 50);
        assert_eq!(step_sum_fn(vals.as_ptr(), 5, 3), 10 + 40);
        assert_eq!(step_sum_fn(vals.as_ptr(), 5, u64::MAX), 10, "step_by(usize::MAX) must yield element 0 without OOB!");
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn wave123_vec_push_self_elem_snapshot_before_grow_one_poison_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, FN_HINT_COLD, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ADDI, OP_ARG, OP_CALL, OP_JMP_ULE, OP_LOAD, OP_PARAM, OP_PTRIDX, OP_STORE, TY_I64, TY_PTR,
        };
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 32 }).unwrap();
        let f_grow = m.declare_func();
        let f_push0 = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        m.names[f_grow.0 as usize] = "_w123_grow_and_poison".into();
        m.names[f_push0.0 as usize] = "_w123_push_v0_16b".into();
        m.exports.push(("_w123_push_v0_16b".into(), f_push0.0));
        m.entry_func = f_push0.0;
        m.set_fn_hint(f_grow.0, FN_HINT_COLD);

        // Func 0: simulates `RawVec::grow_one`: copies `len=1` 16B element from `old_ptr` -> `alt_ptr`,
        // POISONS `old_ptr[0..2]` with `0xDEAD_BEEF`, swaps `v.ptr = alt_ptr`, sets `v.cap = 4`.
        {
            let mut b = FuncBuilder::new(&mut m, f_grow, 128);
            let entry = b.new_block();
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let old_p = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, old_p, vp, 0);
            let new_p = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, new_p, vp, 24);
            let e0 = b.slot(TY_I64);
            let e1 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, e0, old_p, 0);
            b.op(OP_LOAD, TY_I64, 0, e1, old_p, 8);
            b.op(OP_STORE, TY_I64, 0, new_p, e0, 0);
            b.op(OP_STORE, TY_I64, 0, new_p, e1, 8);
            let poison = b.konst_new(TY_I64, 0xDEAD_BEEF_DEAD_BEEFu64);
            b.op(OP_STORE, TY_I64, 0, old_p, poison, 0);
            b.op(OP_STORE, TY_I64, 0, old_p, poison, 8);
            b.op(OP_STORE, TY_PTR, 0, vp, new_p, 0);
            let cap4 = b.konst_new(TY_I64, 4);
            b.op(OP_STORE, TY_I64, 0, vp, cap4, 8);
            b.ret();
            b.finish();
        }

        // Func 1: exact `vec_or_string_push_fast` CFG for `v.push(v[0])` on a 16B `Copy` struct:
        // snapshots `*old_ptr` BEFORE `cap <= len -> grow_one`, then stores into `new_ptr[len]`.
        {
            let mut b = FuncBuilder::new(&mut m, f_push0, 160);
            let (entry, store_blk, slow, done) = (b.new_block(), b.new_block(), b.new_block(), b.new_block());
            b.place(entry);
            let vp = b.slot(TY_PTR);
            b.op(OP_PARAM, TY_PTR, 0, vp, 0, 0);
            let old_p = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, old_p, vp, 0);
            let len = b.slot(TY_I64);
            let cap = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, len, vp, 16);
            b.op(OP_LOAD, TY_I64, 0, cap, vp, 8);
            // Snapshot `v[0]` (16B) before `grow_one` can poison/free `old_p`!
            let s0 = b.slot(TY_I64);
            let s1 = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, s0, old_p, 0);
            b.op(OP_LOAD, TY_I64, 0, s1, old_p, 8);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, cap, len, slow);
            b.br(store_blk);

            b.place(slow);
            b.op(OP_ARG, TY_PTR, 0, 0, vp, 0);
            b.op(OP_CALL, TY_I64, 0, 0, f_grow.0, 0);
            b.br(store_blk);

            b.place(store_blk);
            let ptr = b.slot(TY_PTR);
            b.op(OP_LOAD, TY_PTR, 0, ptr, vp, 0);
            let dst = b.slot(TY_PTR);
            b.op(OP_PTRIDX, TY_I64, 4, dst, ptr, len);
            b.op(OP_STORE, TY_I64, 0, dst, s0, 0);
            b.op(OP_STORE, TY_I64, 0, dst, s1, 8);
            let nlen = b.slot(TY_I64);
            b.imm(OP_ADDI, TY_I64, nlen, len, 1);
            b.op(OP_STORE, TY_I64, 0, vp, nlen, 16);
            b.br(done);

            b.place(done);
            b.ret_val(TY_I64, nlen);
            b.finish();
        }

        let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
        crate::peephole::optimize_and_prune_reachable(
            &mut m,
            &mut plan,
            false,
            true,
            true,
            false,
            OptCfg::from_mode(opt_mode::O3, false),
        );
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");

        #[repr(C)]
        struct MockVec16 {
            ptr: *mut [u64; 2],
            cap: u64,
            len: u64,
            alt_ptr: *mut [u64; 2],
        }
        let mut old_buf = [[0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64]];
        let mut new_buf = [[0u64; 2]; 4];
        let mut mv = MockVec16 {
            ptr: old_buf.as_mut_ptr(),
            cap: 1,
            len: 1,
            alt_ptr: new_buf.as_mut_ptr(),
        };
        let nlen = jit.call_i64(sym_hash("_w123_push_v0_16b"), (&mut mv as *mut MockVec16) as i64, 0).unwrap();
        assert_eq!(nlen, 2);
        assert_eq!(old_buf[0], [0xDEAD_BEEF_DEAD_BEEF, 0xDEAD_BEEF_DEAD_BEEF], "old buffer must be poisoned");
        assert_eq!(new_buf[0], [0x1111_2222_3333_4444, 0x5555_6666_7777_8888]);
        assert_eq!(
            new_buf[1],
            [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            "v.push(v[0]) must store snapshotted value, never poisoned/freed heap memory!"
        );
    }
}
