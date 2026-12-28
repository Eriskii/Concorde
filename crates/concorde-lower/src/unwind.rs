//! Unwinding (`LOWER.md`, "Unwinding"): landing pads for calls, `catch_unwind`, and the panic runtime.
//!
//! Only a module with a personality unwinds (`ModuleBuf::set_personality`: std's `rust_eh_personality`, so programs
//! that link std); without one nothing here emits anything. A call that may unwind while drop entries are live
//! (locals and temporaries with drop glue, whatever their drop flags say) gets a landing pad (`Op::b`): at the end of
//! the function (cold code), the pad saves the exception, drops every live entry newest first (each behind its flag,
//! as a scope exit does), and calls `_Unwind_Resume`. Pads with the same live entries are one pad, and the drop of an
//! entry followed by the same rest is one block shared by every pad that ends that way. A call inside such cleanup
//! code gets the terminate pad: a panic out of a destructor during unwinding aborts through `panic_in_cleanup`, as
//! rustc's `UnwindAction::Terminate(InCleanup)` does. In a fn whose ABI cannot unwind (`extern "C"`), the pads end in
//! `panic_cannot_unwind` instead of `_Unwind_Resume` (rustc 1.99 runs the frame's drops first, then aborts).

use crate::R;
use crate::fx::{DropEnt, Fx, Pl};
use crate::inst::Key;
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::ir::{Block, LPAD_CATCH, Slot};
use concorde_codegen::opcodes::*;
use concorde_ty::solve_cpu::tcx::FxMap;

impl<'m> Fx<'_, '_, 'm> {
    /// A drop entry for the value at `pl` of type `ty` behind `flag`, newer than every entry made before.
    pub fn new_ent(&mut self, pl: Pl, ty: u32, flag: Slot) -> DropEnt {
        self.ent_seq += 1;
        let depth = self.tail_level.unwrap_or(self.scopes.len().saturating_sub(1) as u32);
        DropEnt { pl, ty, flag, seq: self.ent_seq, depth }
    }

    /// Every live drop entry in the order an exit from all scopes drops them: deepest first (a scope's locals by its
    /// index, a temporary by the depth its statement drops it at), newest first within a depth. An evaluated operand
    /// of a call or aggregate (`arg_ents`) is in the scope of that expression, inside its statement's: it goes before
    /// the temporaries of its depth (`f(D(1), g()?)` drops `D(1)`, then the statement's temporaries).
    pub fn live_ents(&self) -> Vec<DropEnt> {
        self.ents_from(0, (0, 0))
    }

    /// The live entries an exit to scope depth `depth` leaves (`live_ents` order): the scopes from `depth`, and the
    /// temporaries and operands past `marks` (`temps` and `arg_ents` lengths when the exited construct began).
    pub fn ents_from(&self, depth: usize, marks: (usize, usize)) -> Vec<DropEnt> {
        let mut live: Vec<(u32, DropEnt)> = self.temps[marks.0.min(self.temps.len())..]
            .iter()
            .map(|e| (e.depth * 2, *e))
            .chain(self.arg_ents[marks.1.min(self.arg_ents.len())..].iter().map(|e| (e.depth * 2 + 1, *e)))
            .collect();
        for (i, s) in self.scopes.iter().enumerate().skip(depth) {
            live.extend(s.iter().map(|e| (i as u32 * 2, *e)));
        }
        if !self.dropping.is_empty() {
            live.retain(|(_, e)| !self.dropping.contains(&e.seq));
        }
        live.sort_unstable_by_key(|(d, e)| std::cmp::Reverse((*d, e.seq)));
        live.into_iter().map(|x| x.1).collect()
    }

    /// Whether a part of a value being made (`arg_ents`: a field made in its place, `hold_part`) lies in the `n` bytes
    /// at `p`.
    pub fn parts_in(&self, p: Pl, n: u32) -> bool {
        use crate::fx::Base;
        self.arg_ents.iter().any(|e| {
            let (a, b) = (e.pl, p);
            let (x, y) = match (a.b, b.b) {
                (Base::Fr(x), Base::Fr(y)) | (Base::Far(x), Base::Far(y)) => (x + a.off, y + b.off),
                (Base::Ptr(s), Base::Ptr(t)) | (Base::Obj(s), Base::Obj(t)) | (Base::Huge(s), Base::Huge(t))
                    if s == t =>
                {
                    (a.off, b.off)
                }
                _ => return false,
            };
            x >= y && x < y + n.max(1)
        })
    }

    /// Drops what a jump out of a loop or labeled block leaves (`ents_from`), without removing anything.
    pub fn drop_exit(&mut self, depth: usize, marks: (usize, usize)) -> R<()> {
        let ents = self.ents_from(depth, marks);
        self.drop_in_order(ents)
    }

    /// Drops `ents` (newest first) on the current path, without removing them from anywhere.
    pub fn drop_ents(&mut self, ents: &[DropEnt]) -> R<()> {
        self.drop_in_order(ents.iter().rev().copied())
    }

    /// Whether condition `c` binds a pattern (`if let`, `while let`, a let chain).
    pub fn has_let(&self, c: u32) -> bool {
        use concorde_check::ast::k;
        match self.nk(c) {
            k::E_LET => true,
            k::E_PAREN => self.has_let(self.kids(c)[0]),
            k::E_BINARY if self.fl(c) & k::F_OP_MASK == k::B_AND => self.kids(c).iter().any(|&x| self.has_let(x)),
            _ => false,
        }
    }

    /// Drops every live entry (`live_ents` order) without removing any: a `return`.
    pub fn drop_live(&mut self) -> R<()> {
        let ents = self.live_ents();
        self.drop_in_order(ents)
    }

    /// The landing pad of a call emitted now, in the form of `Op::b` (0: none).
    /// Reuses pooled `pad_live_buf`/`pad_key_buf` so the common cache-hit path performs zero heap allocations.
    pub fn unwind_pad(&mut self) -> u32 {
        if !self.unwinds {
            return 0;
        }
        if let Some(u) = self.unwind_override {
            return u;
        }
        // A coroutine body's calls always get a pad: a panic poisons the coroutine (`coro.rs`).
        if self.temps.is_empty()
            && self.arg_ents.is_empty()
            && self.scopes.iter().all(|s| s.is_empty())
            && !self.in_coro()
        {
            return if self.nounwind { self.terminate_pad(true) } else { 0 };
        }
        self.pad_live_buf.clear();
        for &e in &self.temps {
            if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                self.pad_live_buf.push((e.depth * 2, e));
            }
        }
        for &e in &self.arg_ents {
            if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                self.pad_live_buf.push((e.depth * 2 + 1, e));
            }
        }
        for (i, s) in self.scopes.iter().enumerate() {
            let d = i as u32 * 2;
            for &e in s {
                if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                    self.pad_live_buf.push((d, e));
                }
            }
        }
        if self.pad_live_buf.len() > 1 {
            self.pad_live_buf.sort_unstable_by_key(|(d, e)| std::cmp::Reverse((*d, e.seq)));
        }
        self.pad_key_buf.clear();
        self.pad_key_buf.extend(self.pad_live_buf.iter().map(|(_, e)| e.seq));
        if let Some(&blk) = self.pads.get(self.pad_key_buf.as_slice()) {
            return blk.0 + 1;
        }
        let blk = self.b.new_block();
        let key = self.pad_key_buf.clone();
        let live: Vec<DropEnt> = self.pad_live_buf.iter().map(|&(_, e)| e).collect();
        self.pads.insert(key, blk);
        self.pending_pads.push((blk, live));
        blk.0 + 1
    }

    /// Creates a dedicated unwind landing pad for in-place `DropAndReplace` (`*ptr = new_val`): drops the old value
    /// in place at `dst` (preserving `Pin` address invariants), and if that drop panics, copies `src` (`new_val`) into
    /// `dst` (plus drop-flag updates) before outer cleanups and `_Unwind_Resume` run.
    pub fn unwind_replace_pad(
        &mut self,
        dst: Pl,
        src: Pl,
        size: u32,
        set_flag: Option<Slot>,
        clear_flags: Vec<Slot>,
    ) -> u32 {
        if !self.unwinds {
            return 0;
        }
        if let Some(u) = self.unwind_override {
            return u;
        }
        self.pad_live_buf.clear();
        for &e in &self.temps {
            if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                self.pad_live_buf.push((e.depth * 2, e));
            }
        }
        for &e in &self.arg_ents {
            if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                self.pad_live_buf.push((e.depth * 2 + 1, e));
            }
        }
        for (i, s) in self.scopes.iter().enumerate() {
            let d = i as u32 * 2;
            for &e in s {
                if self.dropping.is_empty() || !self.dropping.contains(&e.seq) {
                    self.pad_live_buf.push((d, e));
                }
            }
        }
        if self.pad_live_buf.len() > 1 {
            self.pad_live_buf.sort_unstable_by_key(|(d, e)| std::cmp::Reverse((*d, e.seq)));
        }
        let blk = self.b.new_block();
        let live: Vec<DropEnt> = self.pad_live_buf.iter().map(|&(_, e)| e).collect();
        self.pending_pads.push((blk, live));
        self.replace_pads.insert(blk.0, crate::fx::ReplaceCleanup { dst, src, size, set_flag, clear_flags });
        blk.0 + 1
    }

    /// Evaluates call arguments in order. When the program unwinds, each one but the last that is a value with drop
    /// glue is a drop entry while the later ones are evaluated (rustc drops evaluated operands when a later one panics:
    /// `take(D(1), fail())` drops `D(1)`, `x.with(fail())` the moved `x`); the call takes them, so they are gone again
    /// when this returns.
    pub fn eval_args(&mut self, nodes: &[u32]) -> R<Vec<(crate::expr::V, u32)>> {
        use crate::expr::V;
        let mark = self.arg_ents.len();
        let mut vals = Vec::with_capacity(nodes.len());
        for (i, &a) in nodes.iter().enumerate() {
            let (v, t) = self.arg_value(a)?;
            if self.unwinds && i + 1 < nodes.len() && self.cx.needs_drop(t) {
                let pl = match v {
                    V::Mem(p) => p,
                    V::Sc(s, _) => Pl { b: crate::fx::Base::Fr(s), off: 0, meta: None },
                    V::Zst => {
                        let align = self.tl(t)?.align;
                        self.obj(0, align)
                    }
                };
                self.hold_part(pl, t, false);
            }
            vals.push((v, t));
        }
        self.arg_ents.truncate(mark);
        Ok(vals)
    }

    /// The value of argument `a`. One passed by pointer that is no place (a call, an aggregate, a block) is made in
    /// an object of its own (`expr_dest`), which then is the callee's copy (`built_args`, `emit_call`).
    /// Also marks a single-use unaliased `Abi::Ind` parameter/local (at `inline_depth == 0`) as directly reusable in
    /// `built_args`, eliminating prologue/forwarding copies (e.g. `intern_ty(kind)` -> `self.type_.intern(kind, ...)`).
    fn arg_value(&mut self, a: u32) -> R<(crate::expr::V, u32)> {
        use crate::expr::V;
        if self.in_coro() {
            return self.expr_t(a);
        }
        if !self.takes_dest(a) {
            if self.inline_depth == 0
                && self.coro.is_none()
                && let Some(v) = self.single_use_ind_local(a)
                && let Some(&(pl, lt)) = self.locals.get(&v)
                && pl.meta.is_none()
            {
                let t = self.nty(a)?;
                let tl = self.tl(t)?;
                if lt == t
                    && (self.loops.is_empty()
                        || self.cx.needs_drop(t)
                        || is_local_inside_all_enclosing_loops(&self.tb.body, a, v))
                    && crate::abi::Abi::of(&tl) == crate::abi::Abi::Ind
                {
                    let (val, vt) = self.expr_t(a)?;
                    if let V::Mem(q) = val && crate::expr::same_pl(pl, q) {
                        self.built_args.push(pl);
                    }
                    return Ok((val, vt));
                }
            }
            return self.expr_t(a);
        }
        let t = self.nty(a)?;
        let tl = self.tl(t)?;
        if crate::abi::Abi::of(&tl) != crate::abi::Abi::Ind || self.tb.adj.get(&a).is_some_and(|x| !x.is_empty()) {
            return self.expr_t(a);
        }
        let p = self.obj(tl.size, tl.align);
        let (v, t) = self.expr_dest(a, Some(p))?;
        if let V::Mem(q) = v
            && crate::expr::same_pl(p, q)
        {
            self.built_args.push(p);
        }
        Ok((v, t))
    }

    /// Returns binding node `v` when `a` is an unadjusted plain path to local/param `v` (`binding_root(v) == v`)
    /// that is referenced exactly once in the entire body and never captured by any closure.
    fn single_use_ind_local(&self, a: u32) -> Option<u32> {
        use concorde_check::ast::k;
        use concorde_resolve::consts::res;
        let mut e = a;
        for _ in 0..8 {
            if self.tb.adj.get(&e).is_some_and(|x| !x.is_empty()) || self.tb.coerce_to.contains_key(&e) {
                return None;
            }
            if self.nk(e) == k::E_PAREN {
                e = self.kids(e)[0];
                continue;
            }
            break;
        }
        if self.nk(e) != k::E_PATH {
            return None;
        }
        let r = self.tb.body.res[e as usize];
        if res::class(r) != res::LOCAL {
            return None;
        }
        let v = res::payload(r);
        if self.binding_root(v) != v {
            return None;
        }
        if self.tb.closures.iter().any(|c| c.caps.iter().any(|cap| cap.var == v)) {
            return None;
        }
        is_single_use_local(&self.tb.body, v).then_some(v)
    }

    /// A part of an aggregate being built (a field of a struct literal or tuple, an array element), stored at `pl`:
    /// when the program unwinds and it needs drop, it is a drop entry while the later parts are evaluated (rustc drops
    /// the parts built when a later one panics). The caller truncates `arg_ents` when the aggregate is done.
    pub fn hold_part(&mut self, pl: Pl, t: u32, last: bool) {
        if self.unwinds && !last && self.cx.needs_drop(t) {
            let one = self.konst(TY_I8, 1);
            let e = self.new_ent(pl, t, one);
            self.arg_ents.push(e);
        }
    }

    /// Runs `f` (which emits one call) with the landing pad of a call emitted now.
    pub fn with_pad<T>(&mut self, f: impl FnOnce(&mut FuncBuilder<'m>) -> T) -> T {
        // A callee that cannot unwind needs no pad (rustc's `UnwindAction::Unreachable`).
        let nu = std::mem::take(&mut self.callee_nounwind);
        self.b.unwind = if nu { 0 } else { self.unwind_pad() };
        let r = f(&mut self.b);
        self.b.unwind = 0;
        r
    }

    /// A terminate pad (`Op::b` form): `core::panicking::panic_in_cleanup()` (`abi` false) or `panic_cannot_unwind()`,
    /// which abort.
    pub fn terminate_pad(&mut self, abi: bool) -> u32 {
        let blk = *self.terminate[abi as usize].get_or_insert_with(|| self.b.m.new_block());
        blk.0 + 1
    }

    /// Emits the landing pads the calls asked for, and the blocks they share.
    pub fn emit_pads(&mut self) -> R<()> {
        if !self.pending_pads.is_empty() {
            self.emit_cleanups()?;
        }
        for (abi, lang) in [(false, "panic_in_cleanup"), (true, "panic_cannot_unwind")] {
            if let Some(t) = self.terminate[abi as usize] {
                self.b.place(t);
                // (It aborts: nothing's storage is needed, as rustc's `UnwindAction::Terminate` has no block.)
                self.coro_dead_all_but(&[]);
                let def =
                    self.cx.def_at("core::panicking::", lang).ok_or_else(|| format!("no core::panicking::{lang}"))?;
                let f = self.cx.func_id(self.b.m, Key::item(def, vec![]));
                self.b.call(f, &[], None);
                self.b.trap();
                self.b.block();
            }
        }
        Ok(())
    }

    fn emit_cleanups(&mut self) -> R<()> {
        let exc = self.b.slot(TY_PTR);
        let resume = self.b.new_block();
        // The drop of an entry, then the block of the rest: (entry, rest) -> block.
        let mut chain: FxMap<(u32, u32), Block> = FxMap::default();
        let mut drops: Vec<(Block, DropEnt, Block, bool)> = vec![];
        for (blk, live) in std::mem::take(&mut self.pending_pads) {
            let mut next = resume;
            for (i, e) in live.iter().enumerate().rev() {
                next = *chain.entry((e.seq, next.0)).or_insert_with(|| {
                    let c = self.b.m.new_block();
                    // An `arg_ents` entry for a moved local shares its `Base::Obj` with the local's scope entry
                    // later in `live`: only end the object's storage on the last entry referencing it.
                    let end_obj = !matches!(e.pl.b, crate::fx::Base::Obj(_))
                        || !live[i + 1..].iter().any(|r| r.pl.b == e.pl.b);
                    drops.push((c, *e, next, end_obj));
                    c
                });
            }
            self.b.place(blk);
            self.b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
            if let Some(rc) = self.replace_pads.remove(&blk.0) {
                self.copy(rc.dst, rc.src, rc.size);
                if let Some(f) = rc.set_flag {
                    self.set_flag(f, 1);
                }
                for f in rc.clear_flags {
                    self.set_flag(f, 0);
                }
            }
            if self.in_coro() {
                self.coro_set_state(crate::coro::POISONED);
            }
            if self.coro.is_some() {
                self.coro_dead_all_but(&live);
            }
            self.b.br(next);
        }
        // Calls in cleanup code abort when they unwind; its drops are synchronous (`async_drop.rs`).
        let t = self.terminate_pad(false);
        let saved = self.unwind_override.replace(t);
        let sync = self.coro.as_mut().map(|c| std::mem::replace(&mut c.sync_drops, true));
        for (c, e, next, end_obj) in drops {
            self.b.place(c);
            self.drop_ent(e)?;
            if end_obj {
                self.coro_temp_end(&e);
            }
            self.b.br(next);
        }
        self.unwind_override = saved;
        if let (Some(c), Some(s)) = (self.coro.as_mut(), sync) {
            c.sync_drops = s;
        }
        self.b.place(resume);
        if self.nounwind {
            let t = self.terminate_pad(true);
            self.b.br(Block(t - 1));
            self.b.block();
            return Ok(());
        }
        let imp = self.import_c("_Unwind_Resume");
        self.b.call_ext(imp, &[(TY_PTR, exc)], None);
        self.b.trap();
        self.b.block();
        Ok(())
    }

    /// `catch_unwind(try_fn, data, catch_fn)`: calls `try_fn(data)` with a catching landing pad; there it calls
    /// `catch_fn(data, exception)` and the result is 1, else 0.
    pub fn catch_unwind(&mut self, try_fn: Slot, data: Slot, catch_fn: Slot) -> Slot {
        let r = self.b.slot(TY_I32);
        if !self.unwinds {
            // No unwinding: nothing can reach the catch.
            self.with_pad(|b| b.call_ind(try_fn, &[(TY_PTR, data)], None));
            self.b.konst(TY_I32, r, 0);
            return r;
        }
        let (catch, done) = (self.b.new_block(), self.b.new_block());
        self.b.unwind = (catch.0 + 1) | LPAD_CATCH;
        self.b.call_ind(try_fn, &[(TY_PTR, data)], None);
        self.b.unwind = 0;
        self.b.konst(TY_I32, r, 0);
        self.b.br(done);
        self.b.place(catch);
        let exc = self.b.slot(TY_PTR);
        self.b.op(OP_RETVAL, TY_PTR, 0, exc, 0, 0);
        self.with_pad(|b| b.call_ind(catch_fn, &[(TY_PTR, data), (TY_PTR, exc)], None));
        self.b.konst(TY_I32, r, 1);
        self.b.br(done);
        self.b.place(done);
        r
    }

    /// The panic runtime's `extern` entry points std and `panic_unwind` declare, when the program unwinds: the
    /// definitions of `#[rustc_std_internal_symbol]` fns in the crate that has them (`panic_unwind` starts and
    /// catches panics, std handles a dropped or foreign exception).
    /// `__rust_abort` (panic_abort's `__rust_start_panic` calls it) is std's, unwinding or not.
    pub fn internal_symbol(&self, name: &str) -> Option<u32> {
        if name == "__rust_abort" {
            return self.cx.f.def("std::rt::__rust_abort");
        }
        if !self.unwinds {
            return None;
        }
        // `-C panic=abort`: `panic_abort` starts a panic by aborting (std's `__rust_abort`), so nothing unwinds.
        let path = match name {
            "__rust_start_panic" if self.cx.panic_abort => "panic_abort::__rust_start_panic",
            "__rust_panic_cleanup" if self.cx.panic_abort => "panic_abort::__rust_panic_cleanup",
            "__rust_abort" => "std::rt::__rust_abort",
            "__rust_start_panic" => "panic_unwind::__rust_start_panic",
            "__rust_panic_cleanup" => "panic_unwind::__rust_panic_cleanup",
            "__rust_drop_panic" => "std::panicking::__rust_drop_panic",
            "__rust_foreign_exception" => "std::panicking::__rust_foreign_exception",
            _ => return None,
        };
        self.cx.f.def(path)
    }
}

/// Returns `true` iff every loop (`E_LOOP | E_WHILE | E_FOR`) enclosing expression `use_node` also encloses binding
/// `v` (so `v` is freshly initialized on every iteration and single-use `built_args` forwarding cannot corrupt a
/// subsequent iteration).
fn is_local_inside_all_enclosing_loops(body: &concorde_check::ast::Body, mut use_node: u32, v: u32) -> bool {
    use concorde_check::ast::{NONE, k};
    for _ in 0..64 {
        let p = body.parent.get(use_node as usize).copied().unwrap_or(NONE);
        if p == NONE || (p as usize) >= body.len() {
            return true;
        }
        if matches!(body.kind[p as usize], k::E_LOOP | k::E_WHILE | k::E_FOR)
            && !(v > p && v < body.end(p))
        {
            return false;
        }
        use_node = p;
    }
    false
}

/// Returns `true` iff local/param binding `v` has no or-pattern alias and is referenced by `E_PATH`/`E_FIELD_INIT`
/// exactly once in `body` (bounded at 2048 nodes to keep cold `-O0` lowering O(1) on giant tables).
fn is_single_use_local(body: &concorde_check::ast::Body, v: u32) -> bool {
    use concorde_check::ast::{NONE, k};
    use concorde_resolve::consts::res;
    if body.kind.len() > 2048 || body.alias.get(v as usize).copied().unwrap_or(NONE) != NONE {
        return false;
    }
    let mut uses = 0u32;
    for (i, &kd) in body.kind.iter().enumerate() {
        if body.alias.get(i).copied() == Some(v) {
            return false;
        }
        if matches!(kd, k::E_PATH | k::E_FIELD_INIT) {
            let r = body.res[i];
            if res::class(r) == res::LOCAL && res::payload(r) == v {
                uses += 1;
                if uses > 1 {
                    return false;
                }
            }
        }
    }
    uses == 1
}

#[cfg(test)]
mod tests {
    use super::is_single_use_local;
    use concorde_check::ast::{Body, NONE, k};
    use concorde_resolve::consts::res;

    fn mk_body(items: &[(u16, u32, u32)]) -> Body {
        let mut b = Body::default();
        for &(kind, r, alias) in items {
            b.kind.push(kind);
            b.res.push(r);
            b.alias.push(alias);
        }
        b
    }

    #[test]
    fn is_single_use_local_accepts_unique_use_and_rejects_multi_or_alias() {
        let local_0 = res::make(res::LOCAL, 0);
        // Unique `E_PATH` reference to binding 0 -> true.
        let b1 = mk_body(&[(k::PAT_IDENT, 0, NONE), (k::E_PATH, local_0, NONE)]);
        assert!(is_single_use_local(&b1, 0));

        // Two `E_PATH` references -> false.
        let b2 = mk_body(&[(k::PAT_IDENT, 0, NONE), (k::E_PATH, local_0, NONE), (k::E_PATH, local_0, NONE)]);
        assert!(!is_single_use_local(&b2, 0));

        // `E_PATH` + shorthand `E_FIELD_INIT` -> false.
        let b3 = mk_body(&[(k::PAT_IDENT, 0, NONE), (k::E_PATH, local_0, NONE), (k::E_FIELD_INIT, local_0, NONE)]);
        assert!(!is_single_use_local(&b3, 0));

        // Or-pattern alias pointing at binding 0 -> false.
        let b4 = mk_body(&[(k::PAT_IDENT, 0, NONE), (k::PAT_IDENT, 0, 0), (k::E_PATH, local_0, NONE)]);
        assert!(!is_single_use_local(&b4, 0));

        // Zero references -> false.
        let b0 = mk_body(&[(k::PAT_IDENT, 0, NONE)]);
        assert!(!is_single_use_local(&b0, 0));
    }

    #[test]
    fn is_local_inside_all_enclosing_loops_allows_loop_local_and_rejects_outer_local() {
        use super::is_local_inside_all_enclosing_loops;

        let mut b = Body::default();
        let root = b.push(k::E_BLOCK, 0, 0, NONE, [0, 0]);
        let outer_var = b.push(k::PAT_IDENT, 0, 0, root, [0, 0]);
        let lp = b.push(k::E_LOOP, 0, 0, root, [0, 0]);
        let inner_var = b.push(k::PAT_IDENT, 0, 0, lp, [0, 0]);
        let use_in_loop = b.push(k::E_PATH, 0, 0, lp, [0, 0]);
        let use_outside = b.push(k::E_PATH, 0, 0, root, [0, 0]);
        let n = b.len();
        for i in 0..n {
            b.size[i] = 1;
        }
        for i in (1..n).rev() {
            let p = b.parent[i] as usize;
            if p < n {
                b.size[p] += b.size[i];
            }
        }
        assert!(is_local_inside_all_enclosing_loops(&b, use_in_loop, inner_var), "loop-local binding is safe");
        assert!(!is_local_inside_all_enclosing_loops(&b, use_in_loop, outer_var), "outer binding in loop is unsafe");
        assert!(is_local_inside_all_enclosing_loops(&b, use_outside, outer_var), "outside any loop is safe");
    }
}
