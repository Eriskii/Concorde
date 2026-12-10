//! Compile-time values of consts (`TYPES.md`, T5), for what types need: array lengths that name a const
//! (`[0u8; MAX_DEC_N]`). The checker writes such a length as `[UNEVAL, const def, args, 1]`; `mono` replaces it by
//! its value.
//!
//! A const is evaluated by lowering its initializer instance (and everything it calls) into a scratch module with
//! the ordinary lowering, then running it with the IR interpreter (`interp.rs`). The per-module state of `Cx` (the
//! instance table, worklist, rodata and data interning) is set aside meanwhile, so evaluation can nest.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::Key;
use crate::interp::{Interp, Outcome, State};
use concorde_codegen::ir::{Caps, ModuleBuf};
use concorde_ty::consts::{CONST_TAG, ck, ty};
use concorde_ty::solve_cpu::Instance;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashMap;
use std::rc::Rc;

/// The fourth word of an `UNEVAL` const that names a const item (`[UNEVAL, def, args, CONST_ITEM]`); the header
/// lowering's `UNEVAL` (an arena node) has 0 there.
pub const CONST_ITEM: u32 = 1;
/// The low bits of the fourth word of an anonymous const of a body: `[UNEVAL, owner, 0, ANON | node << 2]`; it is
/// evaluated with the generic arguments of the instance whose types mention it.
pub const ANON: u32 = 2;
/// An anonymous const of a fn's signature: `[UNEVAL, fn, 0, SIG_ANON | ARRAY_LEN header node << 2]`.
pub const SIG_ANON: u32 = 3;
/// `args[0]` of an `ANON_CONST` instance with this bit names a signature const (a header node), else a body node.
pub const SIG_BIT: u32 = 1 << 31;

/// `Cx` state that belongs to one module.
#[derive(Default)]
struct ModState {
    fids: FxMap<Key, concorde_codegen::ir::FuncId>,
    queue: Vec<Key>,
    strs: HashMap<Vec<u8>, u32>,
    vtables: FxMap<(u32, u32), u32>,
    statics: FxMap<u32, u32>,
    static_list: Vec<(u32, u32, u32)>,
    locs: HashMap<(String, u32, u32), u32>,
}

impl Cx<'_> {
    fn swap_state(&mut self, st: &mut ModState) {
        std::mem::swap(&mut self.fids, &mut st.fids);
        std::mem::swap(&mut self.queue, &mut st.queue);
        std::mem::swap(&mut self.strs, &mut st.strs);
        std::mem::swap(&mut self.vtables, &mut st.vtables);
        std::mem::swap(&mut self.statics, &mut st.statics);
        std::mem::swap(&mut self.static_list, &mut st.static_list);
        std::mem::swap(&mut self.locs, &mut st.locs);
    }

    /// The bytes of the value of const `def` with generic arguments `args` (monomorphic).
    pub fn eval_const(&mut self, def: u32, args: &[u32]) -> R<Rc<Vec<u8>>> {
        let (d, a) = match self.lc.tcx.solver.resolve_instance(def, args, 0) {
            Instance::Item { def, args } => (def, args),
            other => return Err(format!("const {} resolves to {other:?}", self.path(def))),
        };
        let t = self.w.ty_of[d as usize];
        let t = self.mono(t, &a)?;
        self.eval_key(Key::item(d, a), t)
    }

    /// The bytes of the anonymous const at `node` of `owner`'s body, of type `t`, with the owner's `args`.
    pub fn eval_anon(&mut self, owner: u32, node: u32, args: &[u32], t: u32) -> R<Rc<Vec<u8>>> {
        let mut a = vec![node];
        a.extend_from_slice(args);
        self.eval_key(Key { kind: crate::inst::kind::ANON_CONST, def: owner, args: a }, t)
    }

    /// The checked body of a signature's anonymous const (`prep::prepare_sig_const`).
    pub fn sig_const_body(&mut self, owner: u32, len: u32) -> R<Rc<concorde_check::typed::TypedBody>> {
        if let Some(b) = self.sig_consts.get(&(owner, len)) {
            return Ok(b.clone());
        }
        let p = &mut self.prov;
        let body =
            concorde_check::prep::prepare_sig_const(p.ex, &p.refs, p.dump, &mut p.src, self.f, self.w, owner, len)?
                .ok_or_else(|| format!("no array length expression in the signature of {}", self.path(owner)))?;
        let tcx = &mut self.lc.tcx.solver.tcx;
        let tb = Rc::new(self.sess.check_detached(tcx, body));
        if let Some(u) = &tb.unsupported {
            return Err(format!("array length in the signature of {}: checker: {u}", self.path(owner)));
        }
        self.sig_consts.insert((owner, len), tb.clone());
        Ok(tb)
    }

    fn eval_key(&mut self, key: Key, t: u32) -> R<Rc<Vec<u8>>> {
        let ckey = (key.kind as u32, key.def, key.args.clone());
        if let Some(v) = self.const_vals.get(&ckey) {
            return Ok(v.clone());
        }
        let def = key.def;
        if self.const_active.contains(&ckey) || self.const_active.len() > 32 {
            return Err(format!("const evaluation cycle (or nesting too deep) at {}", self.path(def)));
        }
        let tl = self.tl(t)?;
        let mut m = ModuleBuf::new(self.prov.refs.ctx, Caps { ops: 1 << 18, funcs: 1 << 12, blocks: 1 << 16 })?;
        let mut st = ModState::default();
        self.swap_state(&mut st);
        self.const_active.push(ckey.clone());
        let r = self.eval_in(&mut m, key, &tl);
        self.const_active.pop();
        self.swap_state(&mut st);
        let v = Rc::new(r.map_err(|e| format!("evaluating a const of {}: {e}", self.path(def)))?);
        self.const_vals.insert(ckey, v.clone());
        Ok(v)
    }

    /// Runs `key` in the scratch module `m`, lowering each function only when the run first calls it (lowering
    /// everything reachable would also lower panic paths whose types need the const being evaluated).
    fn eval_in(&mut self, m: &mut ModuleBuf, key: Key, tl: &crate::ty::TL) -> R<Vec<u8>> {
        let f = self.func_id(m, key);
        let n = tl.size as usize;
        let abi = Abi::of(tl);
        let mut st = State::new(f.0, &[]);
        let ret = if abi == Abi::Ind {
            let p = st.alloc_stack(n);
            st = State::new(f.0, &[p]);
            let _ = st.alloc_stack(n);
            Some(p)
        } else {
            None
        };
        let mut lowered: std::collections::HashSet<u32> = std::collections::HashSet::new();
        loop {
            let ready = |g: u32| lowered.contains(&g);
            let out = Interp::new(m, &mut st, &ready).run()?;
            match out {
                Outcome::Need(g) => {
                    // Functions of the scratch module are declared in worklist order.
                    let k = self.queue.get(g as usize).cloned().ok_or("const eval: call of an undeclared function")?;
                    Fx::lower_key(self, m, k, concorde_codegen::ir::FuncId(g))?;
                    if !self.static_list.is_empty() {
                        return Err("reads a static".into());
                    }
                    lowered.insert(g);
                }
                Outcome::Done(x0, x1) => {
                    return Ok(match (abi, ret) {
                        (Abi::Zst, _) => vec![],
                        (_, Some(p)) => {
                            let ready = |g: u32| lowered.contains(&g);
                            Interp::new(m, &mut st, &ready).bytes(p, n)?
                        }
                        _ => {
                            let mut b = x0.to_le_bytes().to_vec();
                            b.extend_from_slice(&x1.to_le_bytes());
                            b.truncate(n);
                            b
                        }
                    });
                }
            }
        }
    }

    /// `t` with every const that names a const item or is an anonymous const replaced by its value (array lengths);
    /// `args` are the generic arguments of the instance whose types are being made concrete.
    pub fn eval_consts(&mut self, t: u32, args: &[u32]) -> R<u32> {
        if t == 0 || t == u32::MAX {
            return Ok(t);
        }
        let al = self.tcx().intern_list(args);
        if let Some(&r) = self.evald.get(&(t, al)) {
            return Ok(r);
        }
        let r = if t & CONST_TAG != 0 {
            let l = self.list(t & !CONST_TAG);
            let value = if l.len() == 4 && l[0] == ck::UNEVAL && l[3] == CONST_ITEM {
                let cargs = if l[2] == 0 { vec![] } else { self.list(l[2]) };
                Some(self.eval_const(l[1], &cargs)?)
            } else if l.len() == 4 && l[0] == ck::UNEVAL && l[3] & 3 == ANON {
                Some(self.eval_anon(l[1], l[3] >> 2, args, ty::UINT0 + 5)?)
            } else if l.len() == 4 && l[0] == ck::UNEVAL && l[3] & 3 == SIG_ANON {
                Some(self.eval_anon(l[1], SIG_BIT | l[3] >> 2, args, ty::UINT0 + 5)?)
            } else {
                None
            };
            if let Some(v) = value {
                let mut b = [0u8; 8];
                let k = v.len().min(8);
                b[..k].copy_from_slice(&v[..k]);
                let n = u64::from_le_bytes(b);
                CONST_TAG | self.tcx().intern_list(&[ck::VALUE, ty::UINT0 + 5, n as u32, (n >> 32) as u32])
            } else {
                t
            }
        } else {
            let mut kids = vec![];
            self.tcx().kids(t, &mut kids);
            if kids.is_empty() {
                t
            } else {
                let mut new = Vec::with_capacity(kids.len());
                for &k in &kids {
                    new.push(self.eval_consts(k, args)?);
                }
                if new == kids { t } else { self.tcx().rebuild(t, &new) }
            }
        };
        self.evald.insert((t, al), r);
        Ok(r)
    }

    /// Array lengths in ADT field types that the header lowering left as `ERROR(const-expr)`
    /// (`TypeId { data: [*const (); 16 / size_of::<*const ()>()] }`): before a layout, each ADT reachable from `t`
    /// gets its field types with those lengths evaluated (signature consts owned by the field), and the layout
    /// engine's shape of it is replaced.
    pub fn fix_shapes(&mut self, t: u32) -> R<()> {
        let mut stack = vec![t];
        while let Some(t) = stack.pop() {
            if t == 0 || t & CONST_TAG != 0 || t as usize >= self.tcx().ents.len() || !self.shapes_seen.insert(t) {
                continue;
            }
            match self.tcx().kind(t) {
                concorde_ty::consts::tk::ADT => {}
                concorde_ty::consts::tk::TUPLE | concorde_ty::consts::tk::ARRAY => {
                    let mut kids = vec![];
                    self.tcx().kids(t, &mut kids);
                    stack.extend(kids);
                    continue;
                }
                _ => continue,
            }
            let kk = concorde_layout::TyCx::kind(&mut self.lc.tcx, t);
            let concorde_layout::tycx::Kind::Adt(a) = kk else { continue };
            let bad = |cx: &mut Self, ft: u32| {
                let mut arrays = vec![];
                array_types(cx.tcx(), ft, &mut arrays);
                arrays.iter().any(|&x| {
                    let li = cx.ent(x)[2];
                    let l = cx.list(li);
                    l.len() < 4 || l[0] != ck::VALUE
                })
            };
            let mut fixed: Option<Vec<Vec<u32>>> = None;
            let e = self.ent(t);
            let (def, args) = (e[1], self.list(e[2]));
            for (vi, v) in a.variants.iter().enumerate() {
                for (fi, &ft) in v.iter().enumerate() {
                    if !bad(self, ft) {
                        continue;
                    }
                    let owner = match self.f.variants.get(&def) {
                        Some(vs) => vs.get(vi).copied().unwrap_or(def),
                        None => def,
                    };
                    let fd = *self.f.fields.get(&owner).and_then(|fs| fs.get(fi)).ok_or("field def")?;
                    let nt = self.field_ty_evaluated(fd, &args)?;
                    fixed.get_or_insert_with(|| a.variants.clone())[vi][fi] = nt;
                }
            }
            let a = match fixed {
                Some(vs) => {
                    let na = std::rc::Rc::new(concorde_layout::tycx::Adt { variants: vs, ..(*a).clone() });
                    self.lc.tcx.shapes.insert(t, na.clone());
                    na
                }
                None => a,
            };
            stack.extend(a.variants.iter().flatten().copied());
        }
        Ok(())
    }

    /// The type of field `fd` with the arguments `args`, its array lengths evaluated (paired in pre-order with the
    /// `ARRAY_LEN` nodes of its declared type).
    fn field_ty_evaluated(&mut self, fd: u32, args: &[u32]) -> R<u32> {
        let decl = self.w.ty_of[fd as usize];
        let mut arrays = vec![];
        array_types(self.tcx(), decl, &mut arrays);
        let mut lens = vec![];
        let dump = self.prov.dump;
        let mut stack = vec![self.w.defs[fd as usize].node];
        while let Some(n) = stack.pop() {
            let kids = dump.children(n);
            for &c in kids.iter().rev() {
                stack.push(c);
            }
            if dump.kind(n) == concorde_syntax::ast::TY_ARRAY {
                if let Some(l) = kids.iter().copied().find(|&c| dump.kind(c) == concorde_syntax::ast::ARRAY_LEN) {
                    lens.push(l);
                }
            }
        }
        if lens.len() != arrays.len() {
            return Err(format!("array lengths of field {} do not match its type", self.path(fd)));
        }
        let mut map = vec![];
        for (&at, &len) in arrays.iter().zip(&lens) {
            let li = self.ent(at)[2];
            let l = self.list(li);
            if l.len() >= 4 && l[0] == ck::VALUE {
                continue;
            }
            let v = self.eval_anon(fd, SIG_BIT | len, args, ty::UINT0 + 5)?;
            let mut b = [0u8; 8];
            b[..v.len().min(8)].copy_from_slice(&v[..v.len().min(8)]);
            let n = u64::from_le_bytes(b);
            let c = self.tcx().intern_list(&[ck::VALUE, ty::UINT0 + 5, n as u32, (n >> 32) as u32]);
            let elem = self.ent(at)[1];
            map.push((at, self.tcx().mk(concorde_ty::consts::tk::ARRAY, elem, c)));
        }
        let mut next = 0;
        let t = replace_arrays(self.tcx(), decl, &map, &mut next);
        self.mono(t, args)
    }
}

fn array_types(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, out: &mut Vec<u32>) {
    // The layout engine's pattern types (`u32 is 1..`) are ids of its own, past every interned type.
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.ents.len() {
        return;
    }
    if tcx.kind(t) == concorde_ty::consts::tk::ARRAY {
        out.push(t);
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    for c in kids {
        array_types(tcx, c, out);
    }
}

/// Replaces the arrays of `map` in `t`, in pre-order (equal array types at two places can have different lengths;
/// the folder skips types without flags, which these are).
fn replace_arrays(tcx: &mut concorde_ty::solve_cpu::Tcx, t: u32, map: &[(u32, u32)], next: &mut usize) -> u32 {
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.ents.len() {
        return t;
    }
    if tcx.kind(t) == concorde_ty::consts::tk::ARRAY {
        if let Some(&(old, new)) = map.get(*next) {
            if old == t {
                *next += 1;
                return new;
            }
        }
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    let new: Vec<u32> = kids.iter().map(|&c| replace_arrays(tcx, c, map, next)).collect();
    if new == kids { t } else { tcx.rebuild(t, &new) }
}
