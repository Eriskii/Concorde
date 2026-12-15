//! Expected types that come later than the expressions they reach (rules 780-782, 1040, 1045): the rounds may fire an
//! expression before the site that gives its expected type. A borrow's operand, a block / `if` / `match` in an
//! expected position and a call in one whose inputs are in its output are marked (`Chk::ref_expect`), and their tails,
//! arms and arguments wait in phase 0 for the type when they could unsize (`fire_coerce` asks `expected_node`,
//! `arm_of_ref_operand`, `arg_of_expected_call`, `tail_of_expected_block` and `borrow_of_ref_operand`). An unsizing site
//! that decides nothing of them, or an argument whose input nothing else decides, lets them decide
//! (`release_expected_call`, `release_expected`).

use crate::ast::{Body, NONE, k};
use crate::cx::{Chk, cm, pk};
use concorde_ty::consts::{tf, tk};

/// Most nodes one release visits.
const MAX_STEPS: usize = 4096;

impl Chk<'_> {
    /// The operand `o` of a borrow (rule 780): a plain block with a tail, an `if` with `else` or a `match` (through
    /// parentheses) is checked against the referent the borrow is expected to have (rustc's `check_expr_addr_of`
    /// gives a sized referent as the operand's expectation): its tail is a coercion site to its type (the parent is
    /// generated first) and its tail or arms wait in phase 0 for that type when they could coerce (`fire_coerce`, which
    /// unifies the operand's type with the target's referent when the borrow coerces). `h(&mut { Box::new(D(1)) })`
    /// against `&mut Box<dyn Tr>`: the block's type was `Box::new`'s `Box<?T>`, the borrow's coercion has no unsizing
    /// through `&mut`, so `?T` became `dyn Tr` (a `Box::<dyn Tr>::new` instance that traps); `&mut if c { Box::new(a) }
    /// else { Box::new(b) }` likewise.
    pub(crate) fn ref_operand_expects(&mut self, bi: usize, o: u32) {
        let b = self.bodies[bi];
        let o = b.unparen(o);
        let go = self.g(bi, o);
        let ok = match b.kind[o as usize] {
            k::E_BLOCK => {
                b.fl(o) & k::F_TRY == 0
                    && Self::coro_block_flavor(b, o).is_none()
                    && b.last_kid(o).is_some_and(|c| b.kind[c as usize] == k::STMT_EXPR)
            }
            k::E_IF => b.fl(o) & k::F_HAS_ELSE != 0,
            k::E_MATCH => b.has_two_kids(o),
            _ => false,
        };
        if ok {
            self.ref_expect.insert(go, ());
            if b.kind[o as usize] == k::E_BLOCK {
                self.tail_coerce[go as usize] = true;
            }
        }
    }

    /// Global node `g`'s body, the body's base and `g`'s local node with the parentheses around it peeled.
    fn unparen_at(&self, g: u32) -> (&Body, u32, u32) {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        (b, base, b.unparen(g - base))
    }

    /// Whether node `g` is a borrow (through parentheses) whose operand waits for the borrow's expected referent
    /// (`Chk::ref_expect`, rule 780).
    pub(crate) fn borrow_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE {
            return false;
        }
        let (b, base, n) = self.unparen_at(g);
        b.kind[n as usize] == k::E_REF
            && b.fl(n) & k::F_REF_RAW == 0
            && b.first_kid(n).is_some_and(|c| self.ref_expect.contains_key(&(base + b.unparen(c))))
    }

    /// A call (through parentheses) whose arguments waited for its expected output (rule 782) meets an unsizing site
    /// that decides nothing of them: they decide. So do the expected nodes whose expectation would have come only
    /// through it (rule 1040): an argument whose target is a variable the call's output holds (or a reference to one),
    /// a block's tail, an `if`'s or `match`'s arms, a borrow's operand, and theirs in turn. `Box::new(Clone::clone(&v[0]))`
    /// against `Box<dyn Tr>` expects nothing of the `clone` (rustc's `rvalue_hint` of `dyn Tr`), so `&v[0]` makes `Self`
    /// the `String`; waiting for the box's expected output made it `dyn Tr`.
    pub(crate) fn release_expected_call(&mut self, g: u32) {
        if g == NONE || self.ref_expect.is_empty() {
            return;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        // (Through the tails of plain blocks: a closure's body `{ gbox(Clone::clone(&v[0])) }` returned as a `Box<dyn
        // Tr>`.)
        let mut root = b.unparen(g - base);
        for _ in 0..64 {
            if b.kind[root as usize] != k::E_BLOCK
                || b.fl(root) & k::F_TRY != 0
                || Self::coro_block_flavor(b, root).is_some()
            {
                break;
            }
            match b.last_kid(root) {
                Some(s) if b.kind[s as usize] == k::STMT_EXPR => root = b.unparen(b.first_kid(s).unwrap()),
                _ => break,
            }
        }
        if matches!(b.kind[root as usize], k::E_CALL | k::E_METHOD) {
            self.release_expected(bi, root);
        }
    }

    /// Releases the expected node `root` of body `bi` (local, a call, block, `if` or `match`) and those whose
    /// expectation would have come only through it (`release_expected_call`).
    pub(crate) fn release_expected(&mut self, bi: usize, root: u32) {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let root = b.unparen(root);
        let mut stack = vec![root];
        for _ in 0..MAX_STEPS {
            let Some(n) = stack.pop() else { break };
            let n = b.unparen(n);
            let kids = b.kid_list(n);
            let was = self.ref_expect.remove(&(base + n)).is_some();
            match b.kind[n as usize] {
                k::E_CALL | k::E_METHOD if was || n == root => {
                    let out = self.ty[(base + n) as usize];
                    stack.extend(kids[1..].iter().filter(|&&a| self.arg_expects_through_call(bi, base + a, out)));
                }
                k::E_BLOCK if was || n == root => {
                    if let Some(&s) = kids.last()
                        && b.kind[s as usize] == k::STMT_EXPR
                    {
                        stack.push(b.kid_list(s)[0]);
                    }
                    self.push_break_values(bi, n, &mut stack);
                }
                k::E_IF if was || n == root => {
                    stack.extend(kids.iter().skip(1).step_by(2).copied());
                    stack.extend(kids.last().copied());
                }
                k::E_MATCH if was || n == root => {
                    let arms = kids[1..].iter().filter(|&&a| b.kind[a as usize] == k::ARM);
                    stack.extend(arms.filter_map(|&a| b.kid_list(a).last().copied()));
                }
                k::E_LOOP if was || n == root => self.push_break_values(bi, n, &mut stack),
                k::E_REF if b.fl(n) & k::F_REF_RAW == 0 => stack.push(kids[0]),
                _ => {}
            }
        }
    }

    /// Pushes the values of the `break`s that leave the loop or labeled block `n` (local) of body `bi`.
    fn push_break_values(&self, bi: usize, n: u32, stack: &mut Vec<u32>) {
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        for x in n + 1..b.end(n) {
            if b.kind[x as usize] == k::E_BREAK && self.target[(base + x) as usize] == base + n {
                stack.extend(b.kid_list(x).into_iter().find(|&v| b.kind[v as usize] != k::LIFETIME));
            }
        }
    }

    /// Whether the argument at global node `ga` of body `bi` coerces to a variable (or a reference to one) that the
    /// call's type `out` holds: its expected type would come only through the call's expected output.
    fn arg_expects_through_call(&mut self, bi: usize, ga: u32, out: u32) -> bool {
        let mut k = 0;
        while let Some(j) = self.body_item(bi as u32, k) {
            k += 1;
            let q = self.pend[j];
            if q.node != ga || q.kind != pk::COERCE {
                continue;
            }
            let mut t = self.shallow(q.b);
            if matches!(self.kind(t), tk::REF | tk::REF_MUT) {
                t = self.shallow(self.ent(t)[1]);
            }
            let Some((v, _)) = self.s.tcx.as_infer(t) else { return false };
            return self.is_unresolved_var(t) && self.var_in(out, &[], &|w| w == v);
        }
        false
    }

    /// At the first phase's fixpoint, each body's earliest coercion site that waits for an expected type is released
    /// (rule 1046): rustc checks expressions in order, each with the expectation it has then, so the first one whose
    /// expectation is still open is checked without one. The rounds then run again. A tail or arm of an expected block,
    /// `if` or `match`, an argument of an expected call (`c = 5`, `6`, `8`) release the node they wait through; an array
    /// element (`c = 1`) meets the others as arms do (`c = 4`), a closure's body or another `c = 1` site decides by its
    /// source (`c = 0`). `let v = Some(gpick(c, a as Box<dyn Tr>, b)); v.get_or_insert_with(|| gbox(D(1)))`: `gpick`'s
    /// arguments waited for an expected output that never comes, the closure's body for its return type; the
    /// arguments go first, so the body coerces to `Box<dyn Tr>`. Returns whether anything was released.
    pub(crate) fn release_first_waits(&mut self) -> bool {
        if self.alive.is_empty() {
            return false;
        }
        // (Body, node, item) of each body's earliest waiting site.
        let mut first: Vec<(u32, u32, usize)> = vec![];
        for k in 0..self.alive.len() {
            let i = self.alive[k] as usize;
            let q = self.pend[i];
            if !q.alive || q.kind != pk::COERCE || q.node == NONE || !self.waits_for_expectation(i) {
                continue;
            }
            match first.iter_mut().find(|f| f.0 == q.body) {
                Some(f) if f.1 > q.node => *f = (q.body, q.node, i),
                Some(_) => {}
                None => first.push((q.body, q.node, i)),
            }
        }
        for &(body, node, i) in &first {
            let bi = body as usize;
            let b = self.bodies[bi];
            let base = self.bi[bi].base;
            let parent = b.parent[(node - base) as usize];
            match self.pend[i].c {
                cm::TAIL => {
                    let blk = b.parent[parent as usize];
                    self.release_expected(bi, blk);
                }
                cm::ARM => {
                    let m = match b.kind[parent as usize] {
                        k::ARM => b.parent[parent as usize],
                        k::E_BREAK => self.target[(base + parent) as usize] - base,
                        _ => parent,
                    };
                    self.release_expected(bi, m);
                }
                cm::POINTEE_OUT | cm::POINTEE_SHARED_OUT | cm::ARG_EXPECTED => self.release_expected(bi, parent),
                // (A closure's body that waited for its return type: what waited for the body's expected type, its
                // tail or arms, the arguments of its call, decides too.)
                _ => {
                    self.pend[i].c = if self.in_array(node) { cm::ARM } else { cm::PLAIN };
                    self.release_expected(bi, node - base);
                }
            }
        }
        !first.is_empty()
    }

    /// Whether the live coercion item `i` waits in the first phase for an expected type (`release_first_waits`).
    fn waits_for_expectation(&mut self, i: usize) -> bool {
        let q = self.pend[i];
        match q.c {
            cm::TAIL => self.tail_of_expected_block(q.node),
            cm::ARM => self.arm_of_ref_operand(q.node),
            cm::POINTEE_OUT | cm::POINTEE_SHARED_OUT | cm::ARG_EXPECTED => self.arg_of_expected_call(q.node),
            cm::EXPECT => {
                let t = self.shallow(q.b);
                if self.is_unresolved_var(t) {
                    true
                } else if matches!(self.kind(t), tk::REF | tk::REF_MUT) {
                    let pt = self.shallow(self.ent(t)[1]);
                    self.is_unresolved_var(pt) && self.is_array_ref(q.a)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Whether global node `g` is an argument of a call or method call (not its callee or receiver).
    pub(crate) fn is_call_arg(&self, g: u32) -> bool {
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let n = g - self.bi[bi].base;
        let p = b.parent[n as usize];
        p != NONE && matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) && b.first_kid(p) != Some(n)
    }

    /// Global node `g` with the parentheses around it peeled.
    pub(crate) fn unparen_g(&self, g: u32) -> u32 {
        let (_, base, n) = self.unparen_at(g);
        base + n
    }

    /// Whether node `g` is an argument of a call whose arguments wait for its expected output (rule 782).
    pub(crate) fn arg_of_expected_call(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let p = b.parent[(g - base) as usize];
        p != NONE && matches!(b.kind[p as usize], k::E_CALL | k::E_METHOD) && self.ref_expect.contains_key(&(base + p))
    }

    /// Whether node `g` (through parentheses) is a block, `if` or `match` in an expected position (rule 781), or a
    /// call whose arguments wait for its expected output (rule 782).
    pub(crate) fn expected_node(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let (_, base, n) = self.unparen_at(g);
        self.ref_expect.contains_key(&(base + n))
    }

    /// Whether node `g` is the tail of a block still waiting for its expected type (rules 780, 781; `c = 7`).
    pub(crate) fn tail_of_expected_block(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let s = b.parent[(g - base) as usize];
        if s == NONE || b.kind[s as usize] != k::STMT_EXPR {
            return false;
        }
        let blk = b.parent[s as usize];
        blk != NONE && self.ref_expect.contains_key(&(base + blk))
    }

    /// Whether node `g` is an arm of an `if` / `match` that waits for its expected type (rules 780, 781).
    pub(crate) fn arm_of_ref_operand(&self, g: u32) -> bool {
        if g == NONE || self.ref_expect.is_empty() {
            return false;
        }
        let bi = self.body_of(g);
        let b = self.bodies[bi];
        let base = self.bi[bi].base;
        let mut p = b.parent[(g - base) as usize];
        if p != NONE && b.kind[p as usize] == k::ARM {
            p = b.parent[p as usize];
        }
        // (A `break` value of a labeled block in an expected position: its arms are the `break`s and the tail.)
        if p != NONE && b.kind[p as usize] == k::E_BREAK {
            let tg = self.target[(base + p) as usize];
            return tg != NONE && self.ref_expect.contains_key(&tg);
        }
        p != NONE && matches!(b.kind[p as usize], k::E_IF | k::E_MATCH) && self.ref_expect.contains_key(&(base + p))
    }

    /// rustc's expected inputs from the expected output, for pointer inputs: an input `*mut ?U` (`&?U`) whose `?U`
    /// is an argument of the ADT output, when the call's value coerces to a known instance of that ADT, gets the
    /// instance's argument (`Box::from_raw_in(raw as *mut [T; 1], alloc)` as a `Box<[T], A>` tail: `?U = [T]`, and the
    /// argument unsizes; unifying with the argument first made the box `Box<[T; 1]>`).
    pub(crate) fn expected_pointee_inputs(&mut self, bi: usize, g: u32, ins: &[u32], out: u32) {
        let so = self.shallow(out);
        if self.kind(so) != tk::ADT {
            return;
        }
        let oargs = self.list(self.ent(so)[2]);
        let mut wanted = vec![];
        for &i in ins {
            let si = self.shallow(i);
            if !matches!(self.kind(si), tk::PTR_MUT | tk::PTR_CONST | tk::REF | tk::REF_MUT) {
                continue;
            }
            let pv = self.shallow(self.ent(si)[1]);
            if !self.is_unresolved_var(pv) {
                continue;
            }
            if let Some(k) =
                oargs.iter().position(|&x| x & concorde_ty::consts::CONST_TAG == 0 && self.shallow(x) == pv)
            {
                wanted.push((pv, k));
            }
        }
        if wanted.is_empty() {
            return;
        }
        let t = self.shallow(self.ty[g as usize]);
        let mut expected = None;
        let mut k = 0;
        while let Some(j) = self.body_item(bi as u32, k) {
            k += 1;
            let q = self.pend[j];
            if !q.alive || q.kind != pk::COERCE || self.shallow(q.a) != t {
                continue;
            }
            let e = self.shallow(q.b);
            if self.kind(e) == tk::ADT && self.ent(e)[1] == self.ent(so)[1] {
                expected = Some(e);
                break;
            }
        }
        let Some(e) = expected else { return };
        let eargs = self.list(self.ent(e)[2]);
        for (pv, k) in wanted {
            if let Some(&ea) = eargs.get(k) {
                self.unify(pv, ea);
            }
        }
    }

    /// Whether input `inp` is `&?T` / `&mut ?T` with `?T` in the call's output `out` (`mem::take(dest: &mut T) -> T`,
    /// `Clone::clone(&self) -> Self`, `Cow::Borrowed(&B) -> Cow<B>`): an expected type of the call's value that comes
    /// later may decide `?T` (`fire_coerce`, rule 782).
    pub(crate) fn pointee_is_output(&mut self, inp: u32, out: u32) -> bool {
        let t = self.shallow(inp);
        if !matches!(self.kind(t), tk::REF | tk::REF_MUT) {
            return false;
        }
        let pt = self.shallow(self.ent(t)[1]);
        let Some((v, _)) = self.s.tcx.as_infer(pt) else { return false };
        self.is_unresolved_var(pt) && self.var_in(out, &[], &|w| w == v)
    }

    /// Whether input `inp` is an unresolved variable `?T` that the output `out` holds (`Some(x)`, `gid(x)`,
    /// `Box::new(x)`): the call's expected output decides it (rule 782).
    /// (Through bindings: `out` may hold a variable bound to `?T`.)
    pub(crate) fn input_in_output(&mut self, inp: u32, out: u32) -> bool {
        let t = self.shallow(inp);
        let Some((v, _)) = self.s.tcx.as_infer(t) else { return false };
        self.is_unresolved_var(t) && self.var_in(out, &[], &|w| w == v)
    }

    /// Whether `t` holds the inference variable `v` (bindings not followed).
    pub(crate) fn mentions_var(&self, t: u32, v: u32) -> bool {
        self.s.tcx.any_node(t, tf::HAS_INFER, &|tcx, y| tcx.as_infer(y).is_some_and(|(w, _)| w == v))
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Body, NONE, k};
    use crate::cx::{Adj, Chk, Lang};
    use crate::exec::Verdict;
    use crate::facts::Facts;
    use concorde_resolve::consts::{dk, res};
    use concorde_ty::consts::{tf, tk};
    use concorde_ty::interner::TyView;
    use concorde_ty::solve_cpu::world::DefInfo;
    use concorde_ty::solve_cpu::{Solver, Tcx, World};

    fn base_tcx() -> Tcx {
        let mut ents = vec![[0u32; 4]];
        for k_ in [tk::BOOL, tk::CHAR, tk::STR, tk::NEVER] {
            ents.push([k_, 0, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::INT, i, 0, 0]);
        }
        for i in 0..6 {
            ents.push([tk::UINT, i, 0, 0]);
        }
        for i in 0..4 {
            ents.push([tk::FLOAT, i, 0, 0]);
        }
        ents.push([tk::ERROR, 0, 0, tf::HAS_ERROR]);
        ents.push([tk::TUPLE, 1, 0, 0]);
        let pool = vec![0u32];
        Tcx::from_view(TyView { ents: &ents, pool: &pool, n_types: ents.len() }, pool.len())
    }

    /// Regression for `parley::style::font::{impl#0}::empty`:
    /// `Self::List(Cow::Borrowed(&[]))` must defer unifying `&[?E; 0]` with `&?B` until `Self::List`
    /// supplies `Cow<[FontVariation]>`, then unsize `&[FontVariation; 0]` to `&[FontVariation]`.
    #[test]
    fn self_variant_cow_borrowed_empty_array_unsizes_to_slice() {
        let mut tcx = base_tcx();
        let empty = tcx.intern_list(&[]);
        // Defs:
        // 0=mod, 1=struct FontVariation, 2=enum Cow<B>, 3=variant Cow::Borrowed, 4=field Borrowed.0 (&B),
        // 5=enum FontVariations, 6=variant FontVariations::List, 7=field List.0 (Cow<[FontVariation]>),
        // 8=impl FontVariations, 9=fn empty() -> FontVariations
        let fv_item_ty = tcx.mk(tk::ADT, 1, empty);
        let slice_fv = tcx.mk(tk::SLICE, fv_item_ty, 0);
        let cow_slice_args = tcx.intern_list(&[slice_fv]);
        let cow_slice = tcx.mk(tk::ADT, 2, cow_slice_args);
        let param_b = tcx.mk(tk::PARAM, 0, 1);
        let ref_param_b = tcx.mk(tk::REF, param_b, 0);
        let fvs_ty = tcx.mk(tk::ADT, 5, empty);
        let fn_list = tcx.intern_list(&[0, fvs_ty]);
        let fn_ty = tcx.mk(tk::FN_PTR, fn_list, 0);
        tcx.freeze();

        let n_defs = 11usize;
        let sym_list = 0u32;
        let mut w = World {
            defs: vec![DefInfo::default(); n_defs],
            gen_total: vec![0; n_defs],
            gen_own: vec![0; n_defs],
            ty_of: vec![0; n_defs],
            lang: vec![0; n_defs],
            dflags: vec![0; n_defs],
            pred_first: vec![0; n_defs],
            pred_count: vec![0; n_defs],
            impl_trait: vec![NONE; n_defs],
            tseg: vec![[0, NONE, 0]; n_defs],
            spec_parent: vec![],
            lang_def: concorde_ty::solve_cpu::world::LangDefs([NONE; concorde_ty::solve_cpu::consts::LANG.len()]),
            ..Default::default()
        };
        w.defs[0] = DefInfo { kind: dk::MOD, parent: NONE, name: 0, node: 0 };
        w.defs[1] = DefInfo { kind: dk::STRUCT, parent: 0, name: 0, node: 0 };
        w.defs[2] = DefInfo { kind: dk::ENUM, parent: 0, name: 0, node: 0 };
        w.gen_total[2] = 1;
        w.gen_own[2] = 1;
        w.defs[3] = DefInfo { kind: dk::VARIANT, parent: 2, name: 0, node: 0 };
        w.gen_total[3] = 1;
        w.defs[4] = DefInfo { kind: dk::FIELD, parent: 3, name: 0, node: 0 };
        w.ty_of[4] = ref_param_b;
        w.defs[5] = DefInfo { kind: dk::ENUM, parent: 0, name: 0, node: 0 };
        w.defs[6] = DefInfo { kind: dk::VARIANT, parent: 5, name: sym_list, node: 0 };
        w.defs[7] = DefInfo { kind: dk::FIELD, parent: 6, name: 0, node: 0 };
        w.ty_of[7] = cow_slice;
        w.defs[8] = DefInfo { kind: dk::IMPL, parent: 0, name: 0, node: 0 };
        w.ty_of[8] = fvs_ty;
        w.defs[9] = DefInfo { kind: dk::FN, parent: 8, name: 2, node: 0 };
        w.ty_of[9] = fn_ty;
        // Register CoerceUnsized with no impls so `Cow` is not treated as a CoerceUnsized pointer.
        w.defs[10] = DefInfo { kind: dk::TRAIT, parent: 0, name: 0, node: 0 };
        w.lang_def[concorde_ty::solve_cpu::consts::lk::COERCE_UNSIZED as usize - 1] = 10;

        let mut f = Facts {
            syms: vec!["List".into(), "B".into(), "empty".into()],
            ctor: vec![2; n_defs],
            has_self: vec![false; n_defs],
            module_of: vec![0; n_defs],
            parents: vec![NONE; n_defs],
            gen_total: w.gen_total.clone(),
            krate: vec![0; n_defs],
            crate_features: vec![vec![]],
            crate_edition: vec![2024],
            ..Default::default()
        };
        f.ctor[3] = 1;
        f.ctor[6] = 1;
        f.fields.insert(3, vec![4]);
        f.fields.insert(6, vec![7]);
        f.variants.insert(5, vec![6]);
        f.parents[8] = 0;
        f.parents[9] = 8;

        // Build AST for `fn empty() -> FontVariations { Self::List(Cow::Borrowed(&[])) }`.
        let mut b = Body { def: 9, ..Default::default() };
        let push = |b: &mut Body, kind, flags, payload, parent| b.push(kind, flags, payload, parent, [0, 0]);
        let close = |b: &mut Body, n: u32| b.size[n as usize] = b.len() as u32 - n;

        let fn_n = push(&mut b, k::FN, 0, 2, NONE);
        let params_n = push(&mut b, k::PARAMS, 0, 0, fn_n);
        close(&mut b, params_n);
        let blk = push(&mut b, k::E_BLOCK, 0, 0, fn_n);
        let stmt = push(&mut b, k::STMT_EXPR, 0, 0, blk);
        let outer_call = push(&mut b, k::E_CALL, 0, 0, stmt);
        let self_list = push(&mut b, k::E_PATH, 0, 0, outer_call);
        b.res[self_list as usize] = res::make(res::SELF_TY_ALIAS, 8);
        b.rest[self_list as usize] = 1;
        let seg_list = push(&mut b, k::PATH_SEG, 0, sym_list, self_list);
        close(&mut b, seg_list);
        close(&mut b, self_list);
        let cow_call = push(&mut b, k::E_CALL, 0, 0, outer_call);
        let cow_path = push(&mut b, k::E_PATH, 0, 0, cow_call);
        b.res[cow_path as usize] = res::make(res::DEF, 3);
        close(&mut b, cow_path);
        let ref_n = push(&mut b, k::E_REF, 0, 0, cow_call);
        let arr_n = push(&mut b, k::E_ARRAY, 0, 0, ref_n);
        close(&mut b, arr_n);
        close(&mut b, ref_n);
        close(&mut b, cow_call);
        close(&mut b, outer_call);
        close(&mut b, stmt);
        close(&mut b, blk);
        close(&mut b, fn_n);

        let lang = Lang::new(&f);
        let solver = Solver::new(&w, tcx);
        let mut chk = Chk::new(&f, &w, solver, &lang, vec![&b]);
        chk.run();
        let (typed, verdicts) = chk.typed_with_verdicts(false);
        assert_eq!(verdicts, vec![Verdict::Clean]);
        assert_eq!(typed[0].ty[outer_call as usize], fvs_ty);
        assert_eq!(typed[0].ty[cow_call as usize], cow_slice, "`Cow::Borrowed(&[])` must resolve to Cow<[FontVariation]>");
        assert!(!typed[0].adj.contains_key(&cow_call), "`Cow` must not be CoerceUnsized");
        let arr_ty = typed[0].ty[arr_n as usize];
        let arr_ent = chk.s.tcx.ent(arr_ty);
        assert_eq!(arr_ent[0], tk::ARRAY);
        assert_eq!(arr_ent[1], fv_item_ty, "`[]` element type must resolve to FontVariation");
        assert!(
            typed[0].adj.get(&ref_n).is_some_and(|adjs| adjs.contains(&Adj::Unsize)),
            "`&[]` must carry Adj::Unsize to `&[FontVariation]`"
        );
        for &n in &[blk, outer_call, self_list, cow_call, cow_path, ref_n, arr_n] {
            let t = typed[0].ty[n as usize];
            assert_eq!(
                chk.s.tcx.flags(t) & tf::HAS_INFER,
                0,
                "expr node {n} still has an unresolved inference variable"
            );
        }
    }
}
