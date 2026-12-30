//! Compile-time const evaluation (`TYPES.md`, T5): lowers initializer instances into recycled scratch modules and
//! runs them with `interp.rs`, setting aside per-module `Cx` state so evaluations can nest.

use crate::R;
use crate::abi::Abi;
use crate::cx::Cx;
use crate::fx::Fx;
use crate::inst::Key;
use crate::interp::{Interp, Outcome, State};
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::{Caps, ModuleBuf, Op};
use concorde_layout::TyCx;
use concorde_resolve::consts::{dk, res};
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk, ty};
use concorde_ty::solve_cpu::Instance;
use concorde_ty::solve_cpu::tcx::FxMap;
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
/// `args[0]` of an `ANON_CONST` instance with this bit names the operand of a promoted `&` in a body (rustc's promoted
/// constant): its value after its adjustments (`Fx::promoted_const`).
pub const PROMOTED_BIT: u32 = 1 << 30;
/// `args[0]` of an `ANON_CONST` instance with this bit names a promotable rvalue before its own autoref adjustments
/// (e.g. `[A, B, C]` in `[A, B, C].iter().cloned()` -> `&'static [T]` in `noq-proto` `SpaceId::iter`).
pub const PROMOTED_RAW_BIT: u32 = 1 << 29;

/// What const evaluation keeps in a `Cx` from one evaluation to the next. A new scratch module (Metal buffers) and
/// interpreter stack (8 MiB) per evaluation cost more than most evaluations: the kernel's VM work behind allocating
/// and freeing them is contended between the lowering shards.
#[derive(Default)]
pub struct Scratch {
    /// Finished scratch modules, emptied (`recycle`).
    pub(crate) modules: Vec<ModuleBuf>,
    /// Interpreter stacks, zeroed (`State::take_stack`).
    pub(crate) stacks: Vec<Vec<u8>>,
    /// Whether the anonymous const `(owner, node)` uses its owner's generic arguments (`anon_is_generic`).
    generic: FxMap<(u32, u32), bool>,
    /// Lowering for const evaluation (a scratch module): `Fx::ceval_intrinsic` lowers the intrinsics whose meaning
    /// differs at compile time (`const_eval_select`'s const arm, the const heap, `ptr_guaranteed_cmp`).
    pub mode: bool,
    /// Consts whose evaluation failed (with why): they are not tried again.
    failed: FxMap<(u32, u32, Vec<u32>), String>,
    /// Values placed in the current module (`install`), by the address of their `Rc`: `(val, in_rodata, offset)`.
    installed: FxMap<usize, (Rc<CVal>, bool, u32)>,
    /// Aligned (`align > 1`) read-only blobs interned in the current module's `rodata`: `(align, bytes) -> offset`.
    pub(crate) ro_aligned: FxMap<(u32, Vec<u8>), u32>,
    /// A const an evaluation `NEST` levels deep needed (with its type): the evaluations under way stop, and the
    /// outermost evaluates it first (`eval_key`).
    need: Option<(Key, u32)>,
}

/// Maximum alignment of an item placed into `ModuleBuf::rodata` (Mach-O `__TEXT,__const`, ELF `.rodata`, and JIT
/// `.rodata` are all 16-byte aligned; over-aligned items with `align > 16` stay in `ModuleBuf::data`).
const MAX_RODATA_ALIGN: usize = 16;

/// Whether a compile-time constant blob is eligible for `ModuleBuf::rodata` (`GlobalKind::Rodata`):
/// immutable (`allow_rodata`, no `UnsafeCell`/`static mut`/`CTarget::Own`), outside const-eval scratch mode,
/// relocation-free (`!has_ptrs`), and within section alignment (`align <= 16`).
#[inline]
pub(crate) fn can_place_in_rodata(allow_rodata: bool, ceval_mode: bool, has_ptrs: bool, align: usize) -> bool {
    allow_rodata && !ceval_mode && !has_ptrs && align <= MAX_RODATA_ALIGN
}

/// How many const evaluations nest natively (lowering one evaluation's code needs another's value; each level holds a
/// scratch module and an interpreter stack). A deeper one is evaluated from the outermost's explicit stack instead.
const NEST: usize = 8;

/// A scratch module's initial capacity (grown on demand if a huge const or coroutine measurement overflows).
const SCRATCH_CAPS: Caps = Caps { ops: 1 << 18, funcs: 1 << 12, blocks: 1 << 16 };

impl Scratch {
    /// `n` scratch modules and interpreter stacks made ahead (`crate::Ahead`, while the bodies are checked), with the
    /// pages a first evaluation writes faulted in: the starting context's evaluations (the thread-locals' initial
    /// values, the first const evaluation of the build, nesting three deep) then make none, which cost about as much
    /// as lowering what they run.
    pub fn ahead(ctx: &concorde_gpu::MetalContext, n: usize) -> R<Scratch> {
        const TOUCH: usize = 256 << 10;
        let mut s = Scratch::default();
        for _ in 0..n {
            let mut m = ModuleBuf::new(ctx, SCRATCH_CAPS)?;
            let per = |size: usize| (16 << 10) / size;
            let ops = m.ops.as_mut_slice();
            let n_ops = ops.len().min(TOUCH / std::mem::size_of::<Op>());
            for o in ops[..n_ops].iter_mut().step_by(per(std::mem::size_of::<Op>())) {
                *o = Op::default();
            }
            for x in [m.func_first_op.as_mut_slice(), m.block_first_op.as_mut_slice()] {
                let n = x.len().min(TOUCH / 4);
                for w in x[..n].iter_mut().step_by(per(4)) {
                    // SAFETY: a valid reference; volatile so that the write of the zero already there stays.
                    unsafe { std::ptr::write_volatile(w, 0) };
                }
            }
            s.modules.push(m);
            s.stacks.push(State::stack_ahead(TOUCH));
        }
        Ok(s)
    }

    /// Whether it holds no scratch module or stack.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty() && self.stacks.is_empty()
    }

    /// The scratch modules and stacks, for another context (the rest names the interner and module of this one).
    pub fn reuse(&mut self) -> Scratch {
        Scratch {
            modules: std::mem::take(&mut self.modules),
            stacks: std::mem::take(&mut self.stacks),
            generic: std::mem::take(&mut self.generic),
            ..Default::default()
        }
    }

    /// Drops cached `(Rc<CVal>, ..)` references installed into the finished module so every `Rc<CVal>` in
    /// `Cx::const_vals` returns to `strong_count == 1` before `Cx::take_garbage` moves them to `CxGarbage: Send`.
    pub(crate) fn clear_installed(&mut self) {
        self.installed.clear();
    }
}

/// A value computed at compile time, as data: its bytes and the pointers in them (rustc's interned allocation with its
/// provenance). A use of a const places it in the module (`Cx::install`).
#[derive(Debug)]
pub struct CVal {
    pub bytes: Vec<u8>,
    pub align: u32,
    /// `(offset, target, offset in the target)` of each pointer in `bytes` (8 bytes at a multiple of 8).
    pub ptrs: Vec<(u32, CTarget, u32)>,
}

/// What a pointer in a `CVal` points at.
#[derive(Debug, Clone)]
pub enum CTarget {
    Func(Key),
    /// A byte string in rodata.
    Ro(Rc<Vec<u8>>),
    /// A static's room (its def).
    Static(u32),
    /// Immutable data shared by content: vtable, `Location`, const value.
    Mem(Rc<CVal>),
    /// Evaluation-owned memory (`&rvalue`, const heap): shared in consts, per-static in statics.
    Own(Rc<CVal>),
}

/// What an evaluation that stopped for a const evaluated first returns (`Scratch::need`).
const NEEDED: &str = "const eval: stopped for a const evaluated first";

/// `m` as `ModuleBuf::new` makes it: no ops, functions, blocks or data, and the used parts of its tables zero.
fn recycle(mut m: ModuleBuf) -> ModuleBuf {
    m.ops.as_mut_slice()[..m.n_ops].fill(Op::default());
    m.func_first_op.as_mut_slice()[..m.n_funcs].fill(0);
    m.block_first_op.as_mut_slice()[..m.n_blocks].fill(0);
    (m.n_ops, m.n_funcs, m.n_blocks, m.entry_func, m.bound_words, m.tbss_len) = (0, 0, 0, 0, 0, 0);
    m.rodata.clear();
    m.rodata_items.clear();
    m.data.clear();
    m.imports.clear();
    m.weak_imports.clear();
    m.dylibs.clear();
    m.import_lib.clear();
    m.relocs.clear();
    m.tlvs.clear();
    m.tdata.clear();
    m.tdata_relocs.clear();
    m.personality = None;
    m.data_items.clear();
    m.immut_data_items.clear();
    m.pinned_data_items.clear();
    m.measured = None;
    m.names.clear();
    m.exports.clear();
    m.data_exports.clear();
    m.init_array = None;
    m.fn_hints.clear();
    m.param_noalias.clear();
    m.param_readonly.clear();
    m.param_word_freeze.clear();
    m.has_nonnull = false;
    m.strip_plan = None;
    m.vtable_method_relocs.clear();
    m.virt_called.clear();
    m.vtable_method_sigs.clear();
    m.virt_call_sites.clear();
    m
}

/// `Cx` state that belongs to one module.
#[derive(Default)]
struct ModState {
    fids: crate::cx::BaseMap<Key, concorde_codegen::ir::FuncId>,
    queue: Vec<Key>,
    strs: crate::cx::BaseMap<Vec<u8>, u32>,
    vtables: crate::cx::BaseMap<(u32, u32), u32>,
    statics: crate::cx::BaseMap<u32, u32>,
    static_list: Vec<(u32, u32, u32)>,
    locs: crate::cx::BaseMap<(u32, u32, u32), u32>,
    ext_funcs: Vec<concorde_codegen::ir::FuncId>,
    items: Vec<crate::merge::Item>,
    installed: FxMap<usize, (Rc<CVal>, bool, u32)>,
    ro_aligned: FxMap<(u32, Vec<u8>), u32>,
    static_vals: Option<crate::cx::BaseMap<u32, ()>>,
}

impl Cx<'_> {
    fn swap_state(&mut self, st: &mut ModState) {
        std::mem::swap(&mut self.ceval.installed, &mut st.installed);
        std::mem::swap(&mut self.ceval.ro_aligned, &mut st.ro_aligned);
        std::mem::swap(&mut self.fids, &mut st.fids);
        std::mem::swap(&mut self.queue, &mut st.queue);
        std::mem::swap(&mut self.strs, &mut st.strs);
        std::mem::swap(&mut self.vtables, &mut st.vtables);
        std::mem::swap(&mut self.statics, &mut st.statics);
        std::mem::swap(&mut self.static_list, &mut st.static_list);
        std::mem::swap(&mut self.locs, &mut st.locs);
        std::mem::swap(&mut self.ext_funcs, &mut st.ext_funcs);
        std::mem::swap(&mut self.items, &mut st.items);
        std::mem::swap(&mut self.static_vals, &mut st.static_vals);
    }

    /// The bytes of the value of const `def` with generic arguments `args` (monomorphic).
    pub fn eval_const(&mut self, def: u32, args: &[u32]) -> R<Rc<CVal>> {
        let (d, a) = match self.resolve_instance(def, args) {
            Instance::Item { def, args } => (def, args),
            other => return Err(format!("const {} resolves to {other:?}", self.path(def))),
        };
        let t = self.w.ty_of[d as usize];
        let t = self.mono(t, &a)?;
        self.eval_key(Key::item(d, a), t)
    }

    fn eval_anon_tagged(&mut self, owner: u32, node: u32, tagged: u32, args: &[u32], t: u32) -> R<Rc<CVal>> {
        let mut a = vec![tagged];
        if !args.is_empty() {
            let generic = match self.ceval.generic.get(&(owner, node)) {
                Some(&g) => g,
                None => {
                    let g = self.anon_is_generic(owner, node);
                    self.ceval.generic.insert((owner, node), g);
                    g
                }
            };
            if generic {
                a.extend_from_slice(args);
            }
        }
        self.eval_key(Key::new(crate::inst::kind::ANON_CONST, owner, a), t)
    }

    /// The bytes of the anonymous const at `node` of `owner`'s body, of type `t`, with the owner's `args` (dropped
    /// when the const does not use them, so every instance shares one evaluation).
    pub fn eval_anon(&mut self, owner: u32, node: u32, args: &[u32], t: u32) -> R<Rc<CVal>> {
        if node & SIG_BIT == 0 && let Some(n) = self.inferred_len(owner, node, args)? {
            return Ok(Rc::new(CVal { bytes: n.to_le_bytes().to_vec(), align: 8, ptrs: vec![] }));
        }
        self.eval_anon_tagged(owner, node, node, args, t)
    }

    /// The value of the promoted operand `node` of `owner`'s body (of type `t`, after adjustments).
    pub fn eval_promoted(&mut self, owner: u32, node: u32, args: &[u32], t: u32) -> R<Rc<CVal>> {
        self.eval_anon_tagged(owner, node, PROMOTED_BIT | node, args, t)
    }

    pub fn eval_promoted_raw(&mut self, owner: u32, node: u32, args: &[u32], t: u32) -> R<Rc<CVal>> {
        self.eval_anon_tagged(owner, node, PROMOTED_RAW_BIT | node, args, t)
    }

    /// The count `_` of an array repeat `[x; _]` (panic_unwind's `private: [ptr::null(); _]`), which the checker leaves
    /// an anonymous const of the `_`: the length of the array type the repeat coerces to.
    fn inferred_len(&mut self, owner: u32, node: u32, args: &[u32]) -> R<Option<u64>> {
        let Ok(tb) = self.body_of(owner) else { return Ok(None) };
        let b = &tb.body;
        if b.kind.get(node as usize) != Some(&k::E_INFER) {
            return Ok(None);
        }
        let Some(rep) =
            (0..b.kind.len() as u32).find(|&n| b.kind[n as usize] == k::E_REPEAT && b.kids(n).get(1) == Some(&node))
        else {
            return Ok(None);
        };
        // Its coercion target, else the field it initializes (a struct literal's fields are unified with theirs).
        let parent = || (0..b.kind.len() as u32).find(|&n| b.kids(n).contains(&rep));
        let ct = match tb.coerce_to.get(&rep) {
            Some(&ct) => ct,
            None => match parent() {
                Some(p) if b.kind[p as usize] == k::E_FIELD_INIT => tb.ty[p as usize],
                _ => return Ok(None),
            },
        };
        let ct = self.eval_consts(ct, args)?;
        if self.tkind(ct) != concorde_ty::consts::tk::ARRAY {
            return Ok(None);
        }
        let len = self.ent(ct)[2];
        let c = self.list(len);
        Ok((c.len() >= 4 && c[0] == ck::VALUE).then(|| c[2] as u64 | (c[3] as u64) << 32))
    }

    /// Whether the anonymous const at `node` of `owner` (a body node, or `SIG_BIT |` a signature's `ARRAY_LEN` node)
    /// uses the owner's generic arguments: a node type, callee argument or coercion target with a generic parameter or
    /// an anonymous const in it, a const parameter's value, or a closure. If not, it lowers to the same code with any
    /// arguments (`atomic_compare_exchange::<T>` names its orderings as `{ AO::Relaxed }`: 30 such consts, for each
    /// `T`). A body that cannot be read counts as generic (its evaluation reports why).
    fn anon_is_generic(&mut self, owner: u32, node: u32) -> bool {
        let (tb, node) = if node & SIG_BIT != 0 {
            let Ok(tb) = self.sig_const_body(owner, node & !SIG_BIT) else { return true };
            let blk = tb.body.kids(0).into_iter().rev().find(|&c| tb.body.kind[c as usize] == k::E_BLOCK);
            let Some(blk) = blk else { return true };
            (tb, blk)
        } else {
            let Ok(tb) = self.body_of(owner) else { return true };
            (tb, node)
        };
        let tb: &TypedBody = &tb;
        let (b, w, tcx) = (&tb.body, self.w, &self.lc.tcx.solver.tcx);
        let generic = |t: u32| uses_generics(tcx, t);
        if node as usize >= b.kind.len() {
            return true;
        }
        (node..b.end(node)).any(|n| {
            let i = n as usize;
            let r = b.res[i];
            // Opaque token builtins (`offset_of!(Self, ...)`): even `usize` may depend on the instance layout.
            matches!(b.kind[i], k::E_CLOSURE | k::E_BUILTIN)
                || tb.ty.get(i).is_some_and(|&t| generic(t))
                || tb.pexp.get(i).is_some_and(|&t| generic(t))
                || tb.callee.get(&n).is_some_and(|(_, a)| a.iter().any(|&t| generic(t)))
                || tb.coerce_to.get(&n).is_some_and(|&t| generic(t))
                || (res::class(r) == res::DEF && w.kind(res::payload(r)) == dk::CONST_PARAM)
        })
    }

    /// The checked body of a signature's anonymous const (checked before lowering: `Session::sig_consts`).
    pub fn sig_const_body(&mut self, owner: u32, len: u32) -> R<std::sync::Arc<concorde_check::typed::TypedBody>> {
        let tb = self
            .sess
            .sig_consts
            .get(&(owner, len))
            .cloned()
            .ok_or_else(|| format!("no array length expression in the signature of {}", self.path(owner)))?;
        if let Some(u) = &tb.unsupported {
            return Err(format!("array length in the signature of {}: checker: {u}", self.path(owner)));
        }
        Ok(tb)
    }

    /// Runs `f` once against an isolated scratch `ModuleBuf`; IR storage grows on demand, and only un-grown
    /// default-sized scratch modules are recycled into the pool (so outlier evaluations do not pin large buffers).
    fn with_scratch_mod<T>(&mut self, f: impl FnOnce(&mut Self, &mut ModuleBuf) -> R<T>) -> R<T> {
        let mut m = match self.ceval.modules.pop() {
            Some(m) => m,
            None => match self.prov.as_ref() {
                Some(p) => ModuleBuf::new(p.refs.ctx, SCRATCH_CAPS)?,
                None => ModuleBuf::new(&concorde_gpu::MetalContext::host_only(), SCRATCH_CAPS)?,
            },
        };
        let mut st = ModState::default();
        self.swap_state(&mut st);
        let (owners, prior, refs) = (self.owners.take(), self.prior.take(), self.refs.take());
        let reserve = std::mem::take(&mut self.small_reserve);
        let out_args_ov = std::mem::take(&mut self.out_args_override);
        let fn_state = (self.ovf, self.inh_ctx, self.cur_key_tag, self.cur_has_infer, self.far_peak, self.colour_retry);
        (self.far_peak, self.colour_retry) = (0, false);
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self, &mut m)));
        (self.ovf, self.inh_ctx, self.cur_key_tag, self.cur_has_infer, self.far_peak, self.colour_retry) = fn_state;
        self.small_reserve = reserve;
        self.out_args_override = out_args_ov;
        (self.owners, self.prior, self.refs) = (owners, prior, refs);
        self.swap_state(&mut st);
        if m.ops.len() == SCRATCH_CAPS.ops
            && m.func_first_op.len() == SCRATCH_CAPS.funcs
            && m.block_first_op.len() == SCRATCH_CAPS.blocks
        {
            self.ceval.modules.push(recycle(m));
        }
        match attempt {
            Ok(res) => res,
            Err(p) => std::panic::resume_unwind(p),
        }
    }

    /// Lowers instance `key` alone into a scratch module and discards it (measuring a coroutine's body area).
    pub(crate) fn scratch_lower(&mut self, key: Key) -> R<()> {
        let has_eh = self.f.def("std::sys::personality::gcc::rust_eh_personality").is_some();
        let (deferred, cur_fn, prev_meas) =
            (self.deferred.take(), self.cur_fn, std::mem::replace(&mut self.coro.measuring, true));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.with_scratch_mod(|cx, m| {
                if has_eh {
                    m.personality = Some((concorde_codegen::ir::FuncId(0), 0));
                }
                let f = cx.func_id(m, key.clone());
                Fx::lower_key(cx, m, &key, f)
            })
        }));
        (self.deferred, self.cur_fn, self.coro.measuring) = (deferred, cur_fn, prev_meas);
        match r {
            Ok(res) => res,
            Err(p) => std::panic::resume_unwind(p),
        }
    }

    /// The value of const instance `key` of type `t`. The outermost evaluation keeps an explicit stack: when a nested
    /// one needs a const `NEST` levels deep (`ceval.need`), the evaluations under way stop (they are not failures), that
    /// const is evaluated, then they are run again. A chain of consts of any length (`consts/chained-constants-
    /// stackoverflow`, `C_n = C_{n-1} + 1`) takes `NEST` native levels at most, and each const is evaluated about twice.
    pub(crate) fn eval_key(&mut self, key: Key, t: u32) -> R<Rc<CVal>> {
        if !self.const_active.is_empty() {
            return self.eval_level(key, t);
        }
        let mut stack = vec![(key, t)];
        let mut scanned: concorde_cpu::FxSet<Key> = Default::default();
        loop {
            let (k, t) = stack.last().cloned().ok_or("const eval: empty stack")?;
            // The consts and statics its initializer names go first (a chain is then evaluated from its end, each
            // const finding the next one's value made: no nesting, nothing stopped).
            if scanned.insert(k.clone()) {
                let deps: Vec<(Key, u32)> =
                    self.const_deps(&k).into_iter().filter(|d| !stack.iter().any(|s| s.0 == d.0)).collect();
                if !deps.is_empty() && stack.len() < 1 << 20 {
                    stack.extend(deps);
                    continue;
                }
            }
            let r = self.eval_level(k.clone(), t);
            match self.ceval.need.take() {
                Some(n) if !stack.iter().any(|(s, _)| *s == n.0) && stack.len() < 1 << 20 => stack.push(n),
                need => {
                    // (A need already on the stack is a cycle through it: this evaluation fails.)
                    if need.is_some() {
                        let e = format!("const evaluation cycle at {}", self.path(k.def));
                        self.ceval.failed.insert((k.kind as u32, k.def, k.args.clone()), e);
                    }
                    stack.pop();
                    if stack.is_empty() {
                        return r;
                    }
                }
            }
        }
    }

    /// The consts and statics (with their types) whose values the initializer of const or static item `k` names by
    /// path and that are not known yet: those `eval_key` evaluates before it. (Lowering the initializer evaluates every
    /// const it names, run or not, so this evaluates nothing more.)
    fn const_deps(&mut self, k: &Key) -> Vec<(Key, u32)> {
        if k.kind != crate::inst::kind::ITEM
            || !k.args.is_empty()
            || !matches!(self.w.kind(k.def), dk::CONST | dk::STATIC | dk::FIELD)
        {
            return vec![];
        }
        let Ok(tb) = self.body_of(k.def) else { return vec![] };
        let b = &tb.body;
        let mut out: Vec<(Key, u32)> = vec![];
        let mut seen_defs: concorde_cpu::FxSet<u32> = Default::default();
        for n in 0..b.kind.len() {
            if b.kind[n] != k::E_PATH {
                continue;
            }
            let d = match tb.callee.get(&(n as u32)) {
                Some((d, a)) if a.is_empty() => *d,
                Some(_) => continue,
                None if res::class(b.res[n]) == res::DEF => res::payload(b.res[n]),
                None => continue,
            };
            if !matches!(self.w.kind(d), dk::CONST | dk::STATIC) || !seen_defs.insert(d) {
                continue;
            }
            let ck = (crate::inst::kind::ITEM as u32, d, vec![]);
            if self.const_vals.contains_key(&ck) || self.ceval.failed.contains_key(&ck) {
                continue;
            }
            let Ok(t) = self.mono(self.w.ty_of[d as usize], &[]) else { continue };
            out.push((Key::item(d, vec![]), t));
        }
        out
    }

    /// One evaluation of `key` (`eval_key`), nested in those of `const_active`.
    fn eval_level(&mut self, key: Key, t: u32) -> R<Rc<CVal>> {
        let ckey = (key.kind as u32, key.def, key.args.clone());
        if let Some(v) = self.const_vals.get(&ckey) {
            return Ok(v.clone());
        }
        if let Some(e) = self.ceval.failed.get(&ckey) {
            return Err(e.clone());
        }
        let def = key.def;
        if self.ceval.need.is_some() {
            return Err(NEEDED.into());
        }
        if self.const_active.contains(&ckey) {
            return Err(format!("const evaluation cycle at {}", self.path(def)));
        }
        // Evaluated by another shard (`ceval_share.rs`).
        if let Some(r) = self.shared_const(&key) {
            match &r {
                Ok(v) => {
                    self.const_vals.insert(ckey, v.clone());
                }
                Err(e) => {
                    self.ceval.failed.insert(ckey, e.clone());
                }
            }
            return r;
        }
        if let Some(v) = self.literal_const(&key, t) {
            let v = Rc::new(v);
            self.const_vals.insert(ckey, v.clone());
            return Ok(v);
        }
        if self.const_active.len() >= NEST {
            self.ceval.need = Some((key, t));
            return Err(NEEDED.into());
        }
        let tl = self.tl(t)?;
        self.const_active.push(ckey.clone());
        if let Some(v) = self.builtin_core_const(&key, tl.size) {
            self.const_active.pop();
            let v = Rc::new(v);
            self.const_vals.insert(ckey, v.clone());
            return Ok(v);
        }
        if self.ceval.need.is_some() {
            self.const_active.pop();
            return Err(NEEDED.into());
        }
        let mode = std::mem::replace(&mut self.ceval.mode, true);
        let static_refs = self.static_refs.len();
        let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.with_scratch_mod(|cx, m| cx.eval_in(m, &key, &tl))
        }));
        self.ceval.mode = mode;
        self.static_refs.truncate(static_refs);
        self.const_active.pop();
        let r = match attempt {
            Ok(res) => res,
            Err(p) => std::panic::resume_unwind(p),
        };
        // (Stopped for a const evaluated first: not a failure.)
        if self.ceval.need.is_some() {
            return Err(NEEDED.into());
        }
        let v = match r {
            Ok(v) => Rc::new(v),
            Err(e) => {
                let e = format!("evaluating a const of {}: {e}", self.path(def));
                // (A cycle depends on what is being evaluated around it.)
                if !e.contains("const evaluation cycle") {
                    self.share_const(&key, Err(&e));
                    self.ceval.failed.insert(ckey, e.clone());
                }
                return Err(e);
            }
        };
        self.share_const(&key, Ok(&v));
        self.const_vals.insert(ckey, v.clone());
        Ok(v)
    }

    /// Direct const-eval shortcut for pure type-layout associated constants in `core::mem::SizedTypeProperties`
    /// (`SIZE`, `ALIGN`, `ALIGNMENT`, `IS_ZST`, `MAX_SLICE_LEN`): computes the value straight from `self.tl(args[0])`
    /// without spinning up the scratch interpreter or needing the `core` trait body in `Session` (pack-only dirty
    /// lowering).
    fn builtin_core_const(&mut self, key: &Key, ret_size: u32) -> Option<CVal> {
        if key.kind != crate::inst::kind::ITEM || key.args.len() != 1 || !self.in_core_or_alloc(key.def) {
            return None;
        }
        let name = self.name_str(key.def);
        if !matches!(name, "SIZE" | "ALIGN" | "ALIGNMENT" | "IS_ZST" | "MAX_SLICE_LEN") {
            return None;
        }
        if !self.path_str(key.def).starts_with("core::mem::SizedTypeProperties::") {
            return None;
        }
        let etl = self.tl(key.args[0]).ok()?;
        sized_type_prop_cval(name, etl.l.size, etl.align, ret_size)
    }

    /// Runs `key` in the scratch module `m`, lowering each function only when the run first calls it (lowering
    /// everything reachable would also lower panic paths whose types need the const being evaluated).
    fn eval_in(&mut self, m: &mut ModuleBuf, key: &Key, tl: &crate::ty::TL) -> R<CVal> {
        let f = self.func_id(m, key.clone());
        let n = tl.size as usize;
        let abi = Abi::of(tl);
        let state = |mem: Option<Vec<u8>>, args: &[u64]| match mem {
            Some(mem) => State::with_stack(f.0, args, mem),
            None => State::new(f.0, args),
        };
        let mut st = state(self.ceval.stacks.pop(), &[]);
        let ret = if abi == Abi::Ind {
            let p = st.alloc_stack(n);
            st = state(Some(st.take_stack()), &[p]);
            let _ = st.alloc_stack(n);
            Some(p)
        } else {
            None
        };
        let r = self.run(m, &mut st, abi, ret, tl);
        self.ceval.stacks.push(st.take_stack());
        r
    }

    /// Runs the evaluation in `st` to its end, lowering what it calls; `ret` is the result's place when it returns by
    /// pointer, `tl` its layout.
    fn run(&mut self, m: &mut ModuleBuf, st: &mut State, abi: Abi, ret: Option<u64>, tl: &crate::ty::TL) -> R<CVal> {
        let (n, align) = (tl.size as usize, tl.align);
        let mut lowered: concorde_cpu::FxSet<u32> = Default::default();
        let mut statics = 0;
        loop {
            // The statics the lowered code addresses get their values when the run first reads them (a const may read
            // an immutable static): one whose address is all that is taken is not evaluated (`static A: &T = &B` with
            // `B` pointing back at `A`).
            while statics < self.static_list.len() {
                let (def, off, t) = self.static_list[statics];
                // (An extern static's address is no value the data image can hold here, except synthetic section bounds.)
                if self.is_foreign(def) && self.link_section_bound_offset(def).is_none() {
                    return Err(format!("takes the address of extern static {}", self.path(def)));
                }
                let len = self.tl(t)?.size;
                st.pending.push((off, len.max(1), statics as u32));
                statics += 1;
            }
            st.statics = self
                .items
                .iter()
                .filter(|it| (it.kind & crate::merge::ik::KIND_MASK) == crate::merge::ik::STATIC)
                .map(|it| (it.off, it.len))
                .collect();
            let ready = |g: u32| lowered.contains(&g);
            let out = Interp::new(m, st, &ready).run();
            if out.is_err()
                && let Some(i) = st.need_static.take()
            {
                let (def, off, t) = self.static_list[i as usize];
                let v = self.eval_key(Key::item(def, vec![]), t).map_err(|e| format!("reads a static: {e}"))?;
                if self.ceval.need.is_some() {
                    return Err(NEEDED.into());
                }
                self.install_at(m, off, &v)?;
                st.pending.retain(|p| p.2 != i);
                st.resume_with_static(m, off, v.bytes.len() as u32);
                continue;
            }
            match out? {
                Outcome::Need(g) => {
                    // Functions of the scratch module are declared in worklist order.
                    let k = self.queue.get(g as usize).cloned().ok_or("const eval: call of an undeclared function")?;
                    Fx::lower_key(self, m, &k, concorde_codegen::ir::FuncId(g))?;
                    if self.ceval.need.is_some() {
                        return Err(NEEDED.into());
                    }
                    lowered.insert(g);
                }
                Outcome::Done(x0, x1) => {
                    // Which bytes are padding and where pointers may be, by the type (else by the words' values).
                    let mut mask = vec![PAD; n];
                    let mask = self.value_mask(tl.ty, 0, &mut mask, 0).is_ok().then_some(mask);
                    let ready = |g: u32| lowered.contains(&g);
                    let mut it = Interp::new(m, st, &ready);
                    let bytes = match (abi, ret) {
                        (Abi::Zst, _) => vec![],
                        (_, Some(p)) => it.bytes(p, n)?,
                        _ => {
                            let mut b = x0.to_le_bytes().to_vec();
                            b.extend_from_slice(&x1.to_le_bytes());
                            b.truncate(n);
                            b
                        }
                    };
                    let mut ex = Extract { items: &self.items, queue: &self.queue, memo: FxMap::default() };
                    return ex.value(&mut it, bytes, align, mask.as_deref());
                }
            }
        }
    }

    /// Places `v` in module `m` as an immutable data item (once per value and module); returns its data offset.
    pub fn install(&mut self, m: &mut ModuleBuf, v: &Rc<CVal>) -> R<u32> {
        self.install_aligned(m, v, 1)
    }

    /// Places `v` in module `m`'s data image with alignment at least `min_align`.
    pub fn install_aligned(&mut self, m: &mut ModuleBuf, v: &Rc<CVal>, min_align: u32) -> R<u32> {
        let (_, off) = self.install_rodata_or_data(m, v, min_align, false)?;
        Ok(off)
    }

    /// Places `v` in module `m` with alignment at least `min_align`, routing pure immutable relocation-free blobs
    /// (`allow_rodata && !self.ceval.mode && v.ptrs.is_empty() && align <= MAX_RODATA_ALIGN`) into `m.rodata`
    /// (`GlobalKind::Rodata`) so downstream constant folding (`sccp`) collapses `const LAYOUT` / const tables directly,
    /// while relocated, mutable/`UnsafeCell`, or over-aligned (`> 16 B`) blobs stay in `m.data`.
    pub fn install_rodata_or_data(
        &mut self,
        m: &mut ModuleBuf,
        v: &Rc<CVal>,
        min_align: u32,
        allow_rodata: bool,
    ) -> R<(bool, u32)> {
        let id = Rc::as_ptr(v) as usize;
        let align = v.align.max(min_align).max(if v.ptrs.is_empty() { 1 } else { 8 }) as usize;
        let want_ro = can_place_in_rodata(allow_rodata, self.ceval.mode, !v.ptrs.is_empty(), align);
        if min_align <= v.align
            && let Some(&(_, ro, o)) = self.ceval.installed.get(&id)
            && ro == want_ro
        {
            // What placing it referred to, this use refers to as well (what `main` reaches, `refs.rs`).
            self.log_targets(m, v)?;
            return Ok((ro, o));
        }
        // (Every item has a place of its own: a zero-sized one takes a byte.)
        let bytes: &[u8] = if v.bytes.is_empty() { &[0] } else { &v.bytes };
        if want_ro {
            let off = self.rodata_aligned(m, bytes, align);
            if min_align <= v.align {
                self.ceval.installed.insert(id, (v.clone(), true, off));
            }
            return Ok((true, off));
        }
        let off = m.add_data(bytes, align);
        let immut = allow_rodata
            && !self.ceval.mode
            && v.ptrs.iter().all(|(_, t, _)| !matches!(t, CTarget::Own(_)));
        let kind = crate::merge::ik::CONTENT | if immut { crate::merge::ik::IMMUT } else { 0 };
        self.log_item(off, bytes.len(), align, kind, 0);
        if min_align <= v.align {
            self.ceval.installed.insert(id, (v.clone(), false, off));
        }
        self.relocate_into(m, off, v, false)?;
        Ok((false, off))
    }

    /// Logs the functions and statics `v` points at, directly or through memory of its own, as `relocate` does when it
    /// places them (each is known by now: these are cache hits).
    fn log_targets(&mut self, m: &mut ModuleBuf, v: &CVal) -> R<()> {
        for (_, t, _) in &v.ptrs {
            match t {
                CTarget::Func(k) => {
                    self.func_id(m, k.clone());
                }
                CTarget::Ro(_) => {}
                CTarget::Static(d) => {
                    let t = self.static_ty(*d)?;
                    self.static_data(m, *d, t)?;
                }
                CTarget::Mem(c) | CTarget::Own(c) => self.log_targets(m, c)?,
            }
        }
        Ok(())
    }

    /// Gives static `def` (of type `t`, whose room at data offset `off` is the last data item made) its value as rustc
    /// has it: its initializer evaluated at compile time, so nothing runs before `main` for it. The memory the
    /// evaluation made (`CTarget::Own`) follows the value in the static's item, a copy of its own (`static mut A: &mut
    /// [u8] = &mut [1]` and `B`'s must not share; nor two statics' `&AtomicU8::new(0)`), placed with the static once by
    /// the merge; immutable memory (vtables, `Location`s, consts' values) is placed once per content, other statics are
    /// their rooms. When the evaluation fails, or the value points at a thread-local, the room stays zero and the
    /// initializer runs before `main` (`static_list`).
    pub(crate) fn static_value(&mut self, m: &mut ModuleBuf, def: u32, t: u32, off: u32) {
        let Ok(v) = self.eval_key(Key::item(def, vec![]), t) else { return };
        let Ok(tl) = self.tl(t) else { return };
        let item = self.items.len() - 1;
        let it = self.items[item];
        if it.off != off
            || (it.kind & crate::merge::ik::KIND_MASK) != crate::merge::ik::STATIC
            || m.data.len() != (off + it.len) as usize
        {
            return;
        }
        if v.bytes.len() != tl.size as usize || !self.placeable(&v) {
            return;
        }
        let o = off as usize;
        m.data[o..o + v.bytes.len()].copy_from_slice(&v.bytes);
        let mut later = vec![];
        let mut placed = FxMap::default();
        let mut own_align = self.items[item].align;
        if self.place_own(m, off, &v, &mut later, &mut placed, &mut own_align).is_err() {
            return;
        }
        self.items[item].len = m.data.len() as u32 - off;
        if (off as usize).is_multiple_of(own_align as usize) {
            self.items[item].align = own_align;
        }
        for (at, target, add) in later {
            let rel_target = match target {
                CTarget::Static(d) => {
                    let r = self.static_ty(*d).and_then(|t| self.static_data(m, *d, t));
                    let Ok(to) = r.and_then(|o| if o & crate::item::TLV == 0 { Ok(o) } else { Err("a thread-local".into()) })
                    else {
                        return;
                    };
                    concorde_codegen::ir::RelocTarget::Data(to)
                }
                CTarget::Mem(c) => {
                    let Ok((ro, to)) = self.install_rodata_or_data(m, c, 1, true) else { return };
                    if ro {
                        concorde_codegen::ir::RelocTarget::Rodata(to)
                    } else {
                        concorde_codegen::ir::RelocTarget::Data(to)
                    }
                }
                _ => return,
            };
            m.add_reloc(at, rel_target, add);
        }
        if !self.ceval.mode
            && !self.is_static_mut(def)
            && !self.is_foreign(def)
            && self.exported_static(def).is_none()
            && !self.item_attr(def, "no_mangle")
            && !self.item_attr(def, "export_name")
            && !self.item_attr(def, "link_section")
            && self.items[item].len == tl.size.max(1)
            && v.ptrs.iter().all(|(_, pt, _)| !matches!(pt, CTarget::Own(_)))
            && self.freeze(t)
        {
            self.items[item].kind |= crate::merge::ik::IMMUT;
        }
        if let Some(s) = self.static_vals.as_mut() {
            s.insert(def, ());
        }
    }

    /// Const-evaluates static `def` into its already-reserved base-data slot `[off..off + size)` without appending
    /// `CTarget::Own` bytes inside a packed custom `#[link_section]` range (any out-of-line allocations append after).
    pub(crate) fn static_value_in_place(&mut self, m: &mut ModuleBuf, def: u32, t: u32, off: u32, size: u32) {
        if self.static_vals.is_none() {
            return;
        }
        let Ok(v) = self.eval_key(Key::item(def, vec![]), t) else { return };
        if v.bytes.len() != size as usize || !self.placeable(&v) {
            return;
        }
        let o = off as usize;
        if o + v.bytes.len() > m.data.len() {
            return;
        }
        if self.relocate_into(m, off, &v, false).is_err() {
            return;
        }
        m.data[o..o + v.bytes.len()].copy_from_slice(&v.bytes);
        if let Some(s) = self.static_vals.as_mut() {
            s.insert(def, ());
        }
    }

    /// Whether `v` can be a static's value: it points at no thread-local (whose address is the thread's; every one has
    /// its variable by now, `thread_locals`).
    fn placeable(&self, v: &CVal) -> bool {
        v.ptrs.iter().all(|(_, t, _)| match t {
            CTarget::Static(d) => !self.statics.get(d).is_some_and(|&o| o & crate::item::TLV != 0),
            CTarget::Mem(c) | CTarget::Own(c) => self.placeable(c),
            _ => true,
        })
    }

    /// The pointers of `v` (at data offset `base`) that point at functions, rodata strings and the evaluation's own
    /// memory, which goes at the end of the data image (once per allocation: `placed`); the others (statics, shared
    /// memory) are left to `later`, after the static's item is closed.
    fn place_own<'v>(
        &mut self,
        m: &mut ModuleBuf,
        base: u32,
        v: &'v CVal,
        later: &mut Vec<(u32, &'v CTarget, u32)>,
        placed: &mut FxMap<usize, u32>,
        max_align: &mut u32,
    ) -> R<()> {
        use concorde_codegen::ir::RelocTarget;
        for (at, t, add) in &v.ptrs {
            let target = match t {
                CTarget::Func(k) => RelocTarget::Func(self.func_id(m, k.clone())),
                CTarget::Ro(b) => RelocTarget::Rodata(self.rodata(m, b)),
                CTarget::Own(c) => {
                    let id = Rc::as_ptr(c) as usize;
                    let o = match placed.get(&id) {
                        Some(&o) => o,
                        None => {
                            let align = c.align.max(if c.ptrs.is_empty() { 1 } else { 8 }) as usize;
                            *max_align = (*max_align).max(align as u32);
                            let o = m.add_data(if c.bytes.is_empty() { &[0] } else { &c.bytes }, align);
                            placed.insert(id, o);
                            self.place_own(m, o, c, later, placed, max_align)?;
                            o
                        }
                    };
                    RelocTarget::Data(o)
                }
                CTarget::Static(_) | CTarget::Mem(_) => {
                    later.push((base + at, t, *add));
                    continue;
                }
            };
            m.add_reloc(base + at, target, *add);
        }
        Ok(())
    }

    /// Writes `v` over the room at data offset `off` of `m` (a static of a scratch module), with its pointers.
    fn install_at(&mut self, m: &mut ModuleBuf, off: u32, v: &Rc<CVal>) -> R<()> {
        let o = off as usize;
        let room = m.data.get_mut(o..o + v.bytes.len()).ok_or("a static's value does not fit its room")?;
        room.copy_from_slice(&v.bytes);
        self.relocate_into(m, off, v, false)
    }

    /// Emits relocations for `v`'s pointers into `m`'s data (or `tdata` for a thread-local template).
    pub(crate) fn relocate_into(&mut self, m: &mut ModuleBuf, off: u32, v: &CVal, tdata: bool) -> R<()> {
        use concorde_codegen::ir::RelocTarget;
        for (at, t, add) in &v.ptrs {
            let target = match t {
                CTarget::Func(k) => RelocTarget::Func(self.func_id(m, k.clone())),
                CTarget::Ro(b) => RelocTarget::Rodata(self.rodata(m, b)),
                CTarget::Static(d) => {
                    let t = self.static_ty(*d)?;
                    let o = self.static_data(m, *d, t)?;
                    if o & crate::item::TLV != 0 {
                        return Err("a const points at a thread-local static".into());
                    }
                    RelocTarget::Data(o)
                }
                CTarget::Mem(c) => {
                    let (ro, to) = self.install_rodata_or_data(m, c, 1, true)?;
                    if ro { RelocTarget::Rodata(to) } else { RelocTarget::Data(to) }
                }
                CTarget::Own(c) => RelocTarget::Data(self.install(m, c)?),
            };
            if tdata {
                m.add_tdata_reloc(off + at, target, *add);
            } else {
                m.add_reloc(off + at, target, *add);
            }
        }
        Ok(())
    }

    /// Evaluates const items and anonymous consts inside type/const `t` with generic arguments `args`.
    pub fn eval_consts(&mut self, t: u32, args: &[u32]) -> R<u32> {
        if t == 0 || t == u32::MAX || !self.has_uneval(t) {
            return Ok(t);
        }
        let al = self.tcx().intern_list(args);
        if let Some(&r) = self.evald.get(&(t, al)) {
            return Ok(r);
        }
        let r = if t & CONST_TAG != 0 {
            let l = self.list(t & !CONST_TAG);
            // Non-scalar consts (`adt_const_params`) stay `UNEVAL` for `Fx::const_param_value`.
            let evaled: Option<(Rc<CVal>, u32)> = if l.len() == 4 && l[0] == ck::UNEVAL {
                match l[3] & 3 {
                    _ if l[3] == CONST_ITEM => {
                        let cargs = if l[2] == 0 { vec![] } else { self.list(l[2]) };
                        let ct = self.w.ty_of[l[1] as usize];
                        match self.mono(ct, &cargs) {
                            Ok(ct) if !plain_scalar(self.tkind(ct)) => None,
                            r => Some((self.eval_const(l[1], &cargs)?, r.unwrap_or(ty::UINT0 + 5))),
                        }
                    }
                    ANON if l[2] != 0 && l[2] != UNSET => None,
                    ANON => match self.anon_arg_ty(l[1], l[3] >> 2, args) {
                        Some(ct) if !plain_scalar(self.tkind(ct)) => {
                            let generic = !args.is_empty() && self.anon_is_generic(l[1], l[3] >> 2);
                            let own = if generic { self.tcx().intern_list(args) } else { UNSET };
                            let kept = CONST_TAG | self.tcx().intern_list(&[ck::UNEVAL, l[1], own, l[3]]);
                            self.evald.insert((t, al), kept);
                            return Ok(kept);
                        }
                        ct => {
                            let et = ct.unwrap_or(ty::UINT0 + 5);
                            Some((self.eval_anon(l[1], l[3] >> 2, args, et)?, et))
                        }
                    },
                    SIG_ANON => {
                        let own = (l[2] != 0 && l[2] != UNSET)
                            .then(|| self.list(l[2]).into_iter().map(|a| self.eval_consts(a, args)).collect::<R<Vec<_>>>())
                            .transpose()?;
                        let eargs = own.as_deref().unwrap_or(args);
                        let mut et = ty::UINT0 + 5;
                        if let Ok(tb) = self.sig_const_body(l[1], l[3] >> 2)
                            && let Some(blk) =
                                tb.body.kids(0).into_iter().rev().find(|&c| tb.body.kind[c as usize] == k::E_BLOCK)
                            && tb.ty[blk as usize] != 0
                            && let Ok(mt) = self.mono(tb.ty[blk as usize], eargs)
                            && plain_scalar(self.tkind(mt))
                        {
                            et = mt;
                        }
                        Some((self.eval_anon(l[1], SIG_BIT | l[3] >> 2, eargs, et)?, et))
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some((v, et)) = evaled {
                let (vty, is_signed) =
                    (if et == ty::BOOL { ty::BOOL } else { ty::UINT0 + 5 }, self.tkind(et) == concorde_ty::consts::tk::INT);
                let v = &v.bytes;
                if v.len() == 16 {
                    let x = u128::from_le_bytes(v.as_slice().try_into().unwrap());
                    let fits64 = if is_signed { (x as i64) as i128 == x as i128 } else { x >> 64 == 0 };
                    let words: &[u32] = if fits64 {
                        &[ck::VALUE, vty, x as u32, (x >> 32) as u32]
                    } else {
                        &[ck::VALUE, ty::UINT0 + 4, x as u32, (x >> 32) as u32, (x >> 64) as u32, (x >> 96) as u32]
                    };
                    CONST_TAG | self.tcx().intern_list(words)
                } else {
                    let fill = if is_signed && !v.is_empty() && v.len() < 8 && v[v.len() - 1] & 0x80 != 0 { 0xFF } else { 0 };
                    let mut b = [fill; 8];
                    let k = v.len().min(8);
                    b[..k].copy_from_slice(&v[..k]);
                    let n = u64::from_le_bytes(b);
                    CONST_TAG | self.tcx().intern_list(&[ck::VALUE, vty, n as u32, (n >> 32) as u32])
                }
            } else {
                t
            }
        } else {
            let mut kids = vec![];
            self.tcx().kids(t, &mut kids);
            if kids.is_empty() {
                t
            } else {
                let new: Vec<u32> = kids.iter().map(|&k| self.eval_consts(k, args)).collect::<R<_>>()?;
                if new == kids { t } else { self.tcx().rebuild(t, &new) }
            }
        };
        self.evald.insert((t, al), r);
        Ok(r)
    }

    fn list_has_uneval(&mut self, l: u32, start: usize) -> bool {
        if l == 0 || l == UNSET {
            return false;
        }
        let len = self.tcx().list(l).len();
        for i in start..len {
            let k = self.tcx().list(l)[i];
            if self.has_uneval(k) {
                return true;
            }
        }
        false
    }

    /// Lock-free cached check whether `t` contains any `ck::UNEVAL` const argument (`shared::tf_bit::UNEVAL_*`).
    #[inline]
    pub(crate) fn has_uneval(&mut self, t: u32) -> bool {
        if t < ty::N_PRESEEDED || t == u32::MAX {
            return false;
        }
        use crate::shared::tf_bit::{UNEVAL_KNOWN as KNOWN, UNEVAL_VAL as VAL};
        let is_const = t & CONST_TAG != 0;
        let sh_idx = if is_const { None } else { self.lc.tcx.shared_index(t) };
        if let Some(b) = self.shared_flag(sh_idx, KNOWN, VAL) {
            return b;
        }
        if sh_idx.is_none()
            && let Some(b) = self.local_flag(t, KNOWN, VAL)
        {
            return b;
        }
        let b = if is_const {
            let c = t & !CONST_TAG;
            c != 0 && self.tcx().list(c).first() == Some(&ck::UNEVAL)
        } else {
            let e = self.tcx().ent(t);
            match e[0] {
                tk::BOOL
                | tk::CHAR
                | tk::INT
                | tk::UINT
                | tk::FLOAT
                | tk::STR
                | tk::NEVER
                | tk::FOREIGN
                | tk::INFER
                | tk::PARAM => return false,
                tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => {
                    if e[1] < ty::N_PRESEEDED {
                        return false;
                    }
                    self.has_uneval(e[1])
                }
                tk::ARRAY => self.has_uneval(e[1]) || self.has_uneval(CONST_TAG | e[2]),
                tk::TUPLE => self.list_has_uneval(e[1], 0),
                tk::FN_PTR => self.list_has_uneval(e[1], 1),
                tk::FN_DEF
                | tk::CLOSURE
                | tk::ADT
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE => self.list_has_uneval(e[2], 0),
                tk::DYN => {
                    let mut kids = vec![];
                    self.tcx().kids(t, &mut kids);
                    kids.into_iter().any(|k| self.has_uneval(k))
                }
                _ => false,
            }
        };
        if sh_idx.is_some() {
            self.set_shared_flag(sh_idx, KNOWN, VAL, b);
        } else {
            self.set_local_flag(t, KNOWN, VAL, b);
        }
        b
    }

    /// Fused single-pass `fix_shapes` + `measure_coros` for compound layouts (`Cx::tl`): walks the ADT/tuple/array/
    /// slice/closure field graph ONCE (1 `TyCx::kind` call per ADT, deferred `args` list copy only when an unevaluated
    /// field exists, reusable `kids` buffer) and returns `(any_fixed, any_coro)` so `Cx::tl` caches strictly clean
    /// ADTs (`!any_fixed && !any_coro`) in cross-shard `sh.canon_layouts` and marks `sh.clean_shapes[root] = 1`.
    pub(crate) fn prepare_compound_layout(&mut self, root: u32) -> R<(bool, bool)> {
        let is_clean = |cx: &Self, id: u32| {
            cx.sh
                .clean_shapes
                .get()
                .and_then(|cs| cs.get(id as usize))
                .is_some_and(|s| s.load(std::sync::atomic::Ordering::Acquire) == 1)
        };
        let root_unmeasured_coro = root != 0
            && root != u32::MAX
            && root & CONST_TAG == 0
            && (root as usize) < self.tcx().n_ents()
            && self.tcx().coro_of(root).is_some()
            && !self.lc.tcx.coro_body.contains_key(&root);
        if !root_unmeasured_coro {
            if is_clean(self, root) {
                self.shapes_seen.insert(root);
                self.coro.seen.insert(root, ());
                return Ok((false, false));
            }
            if self.shapes_seen.contains(&root) && self.coro.seen.contains_key(&root) {
                // Already walked on this shard, but NOT certified globally clean (`is_clean` was false above):
                // never return `(false, false)` so `Cx::tl` cannot cache an uncertified layout in `sh.canon_layouts`!
                return Ok((true, true));
            }
        }
        let mut stack: Vec<u32> = Vec::with_capacity(8);
        stack.push(root);
        let mut local_seen: concorde_cpu::FxSet<u32> = Default::default();
        let mut visited: Vec<u32> = Vec::with_capacity(8);
        let mut kids: Vec<u32> = Vec::new();
        let mut found: Vec<u32> = Vec::new();
        let mut any_fixed = false;
        let mut any_coro = false;
        let mut uncertified = false;
        while let Some(raw_t) = stack.pop() {
            if raw_t == 0 || raw_t == u32::MAX || raw_t & CONST_TAG != 0 {
                continue;
            }
            let t = self.lc.tcx.unpat(raw_t);
            if t == 0 || t == u32::MAX || t & CONST_TAG != 0 || t as usize >= self.tcx().n_ents() {
                continue;
            }
            if !local_seen.insert(t) {
                continue;
            }
            if self.tcx().coro_of(t).is_some() {
                any_coro = true;
                self.coro.has_coro.insert(t);
                if !self.lc.tcx.coro_body.contains_key(&t) && !found.contains(&t) {
                    found.push(t);
                }
            }
            let new_shape = !self.shapes_seen.contains(&t);
            let new_coro = !self.coro.seen.contains_key(&t);
            if !new_shape && self.shapes_fixed.contains(&t) {
                any_fixed = true;
            }
            if !new_coro && self.coro.has_coro.contains(&t) {
                any_coro = true;
            }
            if !new_shape && !new_coro {
                // A previously-seen node that isn't globally certified clean (`is_clean == 1`) may be an intermediate
                // ancestor of a fixed shape: never certify `root` clean!
                if !is_clean(self, t) {
                    uncertified = true;
                }
                continue;
            }
            if is_clean(self, t) && self.tcx().coro_of(t).is_none() {
                self.shapes_seen.insert(t);
                self.coro.seen.insert(t, ());
                continue;
            }
            visited.push(t);
            match self.tcx().kind(t) {
                concorde_ty::consts::tk::ADT => {
                    let concorde_layout::tycx::Kind::Adt(a) = concorde_layout::TyCx::kind(&mut self.lc.tcx, t) else {
                        continue;
                    };
                    let a = if new_shape {
                        let mut fixed: Option<Vec<Vec<u32>>> = None;
                        let mut args_opt: Option<(u32, Vec<u32>)> = None;
                        for (vi, v) in a.variants.iter().enumerate() {
                            for (fi, &ft) in v.iter().enumerate() {
                                if !unevaluated(self.tcx(), ft) {
                                    continue;
                                }
                                let (def, args) = args_opt.get_or_insert_with(|| {
                                    let e = self.ent(t);
                                    (e[1], self.list(e[2]))
                                });
                                let owner = self.f.variants.get(def).and_then(|vs| vs.get(vi).copied()).unwrap_or(*def);
                                let fd = *self.f.fields.get(&owner).and_then(|fs| fs.get(fi)).ok_or("field def")?;
                                let nt = self.field_ty_evaluated(fd, args)?;
                                fixed.get_or_insert_with(|| a.variants.clone())[vi][fi] = nt;
                            }
                        }
                        match fixed {
                            Some(vs) => {
                                any_fixed = true;
                                self.shapes_fixed.insert(t);
                                let na = std::rc::Rc::new(concorde_layout::tycx::Adt { variants: vs, ..(*a).clone() });
                                self.lc.tcx.shapes.insert(t, na.clone());
                                self.lc.remove_cached(t);
                                na
                            }
                            None => a,
                        }
                    } else {
                        a
                    };
                    stack.extend(a.variants.iter().flatten().copied());
                }
                concorde_ty::consts::tk::TUPLE | concorde_ty::consts::tk::ARRAY | concorde_ty::consts::tk::SLICE => {
                    kids.clear();
                    self.tcx().kids(t, &mut kids);
                    stack.extend(kids.iter().copied().filter(|&c| c & CONST_TAG == 0));
                }
                concorde_ty::consts::tk::CLOSURE => {
                    let e = self.ent(t);
                    if let Some(&ups) = self.tcx().list(e[2]).last() {
                        stack.push(ups);
                    }
                }
                concorde_ty::consts::tk::ALIAS_PROJ
                | concorde_ty::consts::tk::ALIAS_INHERENT
                | concorde_ty::consts::tk::ALIAS_FREE
                | concorde_ty::consts::tk::ALIAS_OPAQUE => {
                    if let Ok(n) = self.norm(t) && n != t {
                        stack.push(n);
                    }
                }
                _ => {}
            }
        }
        // Commit `shapes_seen` / `coro.seen` ONLY after the full walk finishes so re-entrant `eval_anon -> tl()` calls
        // never mistake an in-progress outer node (whose children are still on `stack`) for a finished subgraph!
        for &v in &visited {
            self.shapes_seen.insert(v);
            self.coro.seen.insert(v, ());
        }
        self.shapes_seen.insert(root);
        self.coro.seen.insert(root, ());
        if any_fixed {
            for &v in &visited {
                self.shapes_fixed.insert(v);
            }
            self.shapes_fixed.insert(root);
        }
        if any_coro {
            for &v in &visited {
                self.coro.has_coro.insert(v);
            }
            self.coro.has_coro.insert(root);
        }
        if let Some(slot) = self.sh.clean_shapes.get().and_then(|cs| cs.get(root as usize)) {
            if any_fixed || any_coro {
                slot.store(2, std::sync::atomic::Ordering::Release);
            } else if !uncertified {
                slot.store(1, std::sync::atomic::Ordering::Release);
            }
        }
        if !found.is_empty() {
            self.measure_coro_list(found)?;
        }
        Ok((any_fixed || uncertified, any_coro))
    }

    /// The type of field `fd` with the arguments `args`, its array lengths evaluated (paired in pre-order with the
    /// `ARRAY_LEN` nodes of its declared type).
    fn field_ty_evaluated(&mut self, fd: u32, args: &[u32]) -> R<u32> {
        let decl = self.w.ty_of[fd as usize];
        // The prep made the field's anonymous consts (array lengths, generic arguments) `UNEVAL` sites, which `mono`
        // evaluates; the pairing below is for those it left alone.
        let t = self.mono(decl, args)?;
        if !unevaluated(self.tcx(), t) {
            return Ok(t);
        }
        let mut arrays = vec![];
        array_types(self.tcx(), decl, &mut arrays);
        let mut lens = vec![];
        let dump = self.need_prov("field_ty_evaluated")?.dump;
        let mut stack = vec![self.w.defs[fd as usize].node];
        while let Some(n) = stack.pop() {
            let kids = dump.children(n);
            for &c in kids.iter().rev() {
                stack.push(c);
            }
            if dump.kind(n) == concorde_syntax::ast::TY_ARRAY
                && let Some(l) = kids.iter().copied().find(|&c| dump.kind(c) == concorde_syntax::ast::ARRAY_LEN)
            {
                lens.push(l);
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
            let v = &v.bytes;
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

/// Byte classes of a value (`Cx::value_mask`): padding, a byte of a field, the first byte of a word that may be a
/// pointer.
const PAD: u8 = 0;
const DATA: u8 = 1;
const PTR: u8 = 2;

impl Cx<'_> {
    /// Classes the bytes of a value of type `t` at `base` of `mask` (`PAD`, `DATA`, `PTR`): references, raw and fn
    /// pointers are pointers (both words of a fat one), the fields of every variant of an enum are fields (with its
    /// tag), and the bytes of a union, a coroutine or a type without a layout here may be anything.
    fn value_mask(&mut self, t: u32, base: usize, mask: &mut [u8], depth: u32) -> R<()> {
        use concorde_layout::data::{FieldsShape, Variants};
        use concorde_layout::tycx::{AdtKind, Kind};
        // (A pattern-typed field, `u32 is 1..`, is a layout engine id past every interned type: its base type's bytes.)
        let t = self.lc.tcx.unpat(t);
        let tl = self.tl(t)?;
        let size = tl.size as usize;
        let span = mask.get_mut(base..base + size).ok_or("a field outside its value")?;
        let any = |span: &mut [u8]| {
            span.iter_mut().for_each(|b| *b = (*b).max(DATA));
            for i in (0..span.len().saturating_sub(7)).filter(|i| (base + i).is_multiple_of(8)) {
                span[i] = PTR;
            }
        };
        if size == 0 {
            return Ok(());
        }
        if depth > 64 {
            any(span);
            return Ok(());
        }
        let fields = |tl: &crate::ty::TL| match &tl.l.fields {
            FieldsShape::Arbitrary { offsets, .. } => offsets.clone(),
            _ => vec![],
        };
        match self.kind_of(t) {
            Kind::Bool | Kind::Char | Kind::Int(..) | Kind::Float(_) | Kind::Pat(..) => {
                span.iter_mut().for_each(|b| *b = (*b).max(DATA));
            }
            Kind::FnPtr | Kind::Ref(_) | Kind::RawPtr(_) => {
                span.iter_mut().for_each(|b| *b = (*b).max(DATA));
                for i in (0..size).step_by(8).filter(|i| i + 8 <= size) {
                    span[i] = PTR;
                }
            }
            Kind::Array(e, _) => {
                let FieldsShape::Array { stride, count } = tl.l.fields else { return Err("array layout".into()) };
                let stride = stride as usize;
                if count == 0 || stride == 0 {
                    return Ok(());
                }
                // One element's classes, repeated.
                let mut one = vec![PAD; stride];
                self.value_mask(e, 0, &mut one, depth + 1)?;
                for (i, b) in mask[base..base + size].iter_mut().enumerate() {
                    *b = (*b).max(one[i % stride]);
                }
            }
            Kind::Tuple(v) | Kind::Closure(v) => {
                let offs = fields(&tl);
                for (f, o) in v.into_iter().zip(offs) {
                    self.value_mask(f, base + o as usize, mask, depth + 1)?;
                }
            }
            Kind::Adt(a) if a.kind != AdtKind::Union => match &tl.l.variants {
                Variants::Multiple { tag, variants, .. } => {
                    let toff = *fields(&tl).first().ok_or("an enum without its tag")? as usize;
                    let tag_bytes = mask.get_mut(base + toff..base + toff + tag.size() as usize).ok_or("tag")?;
                    tag_bytes.iter_mut().for_each(|b| *b = (*b).max(DATA));
                    for (vl, fs) in variants.iter().zip(&a.variants) {
                        for (&f, &o) in fs.iter().zip(&vl.field_offsets) {
                            self.value_mask(f, base + o as usize, mask, depth + 1)?;
                        }
                    }
                }
                Variants::Single { index } => {
                    let offs = fields(&tl);
                    for (&f, o) in a.variants.get(*index).into_iter().flatten().zip(offs) {
                        self.value_mask(f, base + o as usize, mask, depth + 1)?;
                    }
                }
                Variants::Empty => {}
            },
            _ => any(span),
        }
        Ok(())
    }
}

/// Whether a const of type kind `k` is a word (`ck::VALUE`) in types: integers, `bool`, `char`, floats.
fn plain_scalar(k: u32) -> bool {
    matches!(
        k,
        concorde_ty::consts::tk::INT
            | concorde_ty::consts::tk::UINT
            | concorde_ty::consts::tk::BOOL
            | concorde_ty::consts::tk::CHAR
            | concorde_ty::consts::tk::FLOAT
    )
}

impl Cx<'_> {
    /// The type of the anonymous const at body node `node` of `owner` (a const generic argument), as its parameter
    /// takes it (after a coercion: `b"AAAA"` for a `&'static [u8]`), with the owner's `args`.
    fn anon_arg_ty(&mut self, owner: u32, node: u32, args: &[u32]) -> Option<u32> {
        let tb = self.body_of(owner).ok()?;
        let t = tb.coerce_to.get(&node).copied().or_else(|| tb.ty.get(node as usize).copied())?;
        self.mono(t, args).ok()
    }

    /// A const argument's value as rustc's valtree round trip makes it (`-C opt-level=0`): what it points at in a
    /// static is a copy, immutable memory shared by content like a const's (`const BAR: &usize = &FOO` as `foo::<BAR>`
    /// gives `X` an address other than `&FOO`; tests/ui `statics/const_generics.rs#noopt`). With optimizations LLVM
    /// merges that copy with the static again, so the caller keeps the value as it is then.
    pub fn valtree_copy(&mut self, v: &Rc<CVal>, depth: u32) -> R<Rc<CVal>> {
        if depth > 16 {
            return Err("a const argument nested too deeply".into());
        }
        if !v.ptrs.iter().any(|p| matches!(p.1, CTarget::Static(_) | CTarget::Mem(_) | CTarget::Own(_))) {
            return Ok(v.clone());
        }
        let mut ptrs = Vec::with_capacity(v.ptrs.len());
        for (at, target, off) in &v.ptrs {
            let nt = match target {
                CTarget::Static(d) => {
                    let st = self.static_ty(*d)?;
                    let sv = self.eval_key(Key::item(*d, vec![]), st)?;
                    CTarget::Mem(self.valtree_copy(&sv, depth + 1)?)
                }
                CTarget::Mem(c) | CTarget::Own(c) => CTarget::Mem(self.valtree_copy(c, depth + 1)?),
                other => other.clone(),
            };
            ptrs.push((*at, nt, *off));
        }
        Ok(Rc::new(CVal { bytes: v.bytes.clone(), align: v.align, ptrs }))
    }

    /// The value of the unevaluated const `c` (a list, `CONST_TAG` stripped) that `eval_consts` kept (not a word),
    /// of type `t`.
    pub fn kept_const(&mut self, c: u32, t: u32) -> R<Rc<CVal>> {
        let l = self.list(c);
        if l.len() != 4 || l[0] != ck::UNEVAL {
            return Err("a const parameter without a value".into());
        }
        let own = if l[2] == 0 || l[2] == UNSET { vec![] } else { self.list(l[2]) };
        match l[3] & 3 {
            _ if l[3] == CONST_ITEM => self.eval_const(l[1], &own),
            ANON => {
                // A byte string or array literal for a slice (`function_with_bytes::<b"AAAA">()`): the checker leaves
                // its type `&[u8; 4]`; the value gets the length as its metadata.
                let node = l[3] >> 2;
                let raw = self.body_of(l[1]).ok().and_then(|tb| tb.ty.get(node as usize).copied());
                let raw = match raw {
                    Some(r) => self.mono(r, &own)?,
                    None => t,
                };
                let (rp, tp) = (self.pointee(raw), self.pointee(t));
                if let (Some(rp), Some(tp)) = (rp, tp)
                    && raw != t
                    && self.tkind(rp) == concorde_ty::consts::tk::ARRAY
                    && self.tkind(tp) == concorde_ty::consts::tk::SLICE
                {
                    let v = self.eval_anon(l[1], node, &own, raw)?;
                    let li = self.ent(rp)[2];
                    let len = self.list(li);
                    let n = if len.len() >= 4 && len[0] == ck::VALUE {
                        len[2] as u64 | (len[3] as u64) << 32
                    } else {
                        return Err("an array without its length".into());
                    };
                    let mut bytes = v.bytes.clone();
                    bytes.extend_from_slice(&n.to_le_bytes());
                    let ptrs = v.ptrs.iter().map(|(a, t, o)| (*a, t.clone(), *o)).collect();
                    return Ok(Rc::new(CVal { bytes, align: 8, ptrs }));
                }
                self.eval_anon(l[1], node, &own, t)
            }
            SIG_ANON => self.eval_anon(l[1], SIG_BIT | l[3] >> 2, &own, t),
            _ => Err("a const parameter without a value".into()),
        }
    }
}

/// Whether `t` has a const (array length or generic argument) that is not a value yet for layout computation.
/// Function pointers (`FN_PTR`) and ZST fn items (`FN_DEF`) always have layout-independent fixed representation, so
/// unevaluated array lengths inside type-aliased fn-ptr params/returns (e.g. `ring::aead::quic::Algorithm::new_mask`)
/// never need field AST re-pairing.
fn unevaluated(tcx: &concorde_ty::solve_cpu::Tcx, t: u32) -> bool {
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
        return false;
    }
    if matches!(tcx.kind(t), concorde_ty::consts::tk::FN_PTR | concorde_ty::consts::tk::FN_DEF) {
        return false;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    kids.into_iter().any(|c| {
        if c & CONST_TAG != 0 { tcx.list(c & !CONST_TAG).first() != Some(&ck::VALUE) } else { unevaluated(tcx, c) }
    })
}

/// Whether `t` mentions a generic parameter or an anonymous const (whose value `eval_consts` takes with the instance's
/// arguments). An id that is not a type of the interner counts as generic.
fn uses_generics(tcx: &concorde_ty::solve_cpu::Tcx, t: u32) -> bool {
    if t == 0 || t == u32::MAX {
        return false;
    }
    if t & CONST_TAG == 0 && t as usize >= tcx.n_ents() {
        return true;
    }
    if tcx.arg_flags(t) & tf::HAS_PARAM != 0 {
        return true;
    }
    if t & CONST_TAG != 0 {
        let l = tcx.list(t & !CONST_TAG);
        return l.len() == 4 && l[0] == ck::UNEVAL && matches!(l[3] & 3, ANON | SIG_ANON);
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    kids.into_iter().any(|c| uses_generics(tcx, c))
}

fn array_types(tcx: &concorde_ty::solve_cpu::Tcx, t: u32, out: &mut Vec<u32>) {
    // The layout engine's pattern types (`u32 is 1..`) are ids of its own, past every interned type.
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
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
    if t == 0 || t & CONST_TAG != 0 || t as usize >= tcx.n_ents() {
        return t;
    }
    if tcx.kind(t) == concorde_ty::consts::tk::ARRAY
        && let Some(&(old, new)) = map.get(*next)
        && old == t
    {
        *next += 1;
        return new;
    }
    let mut kids = vec![];
    tcx.kids(t, &mut kids);
    if kids.is_empty() {
        return t;
    }
    let new: Vec<u32> = kids.iter().map(|&c| replace_arrays(tcx, c, map, next)).collect();
    if new == kids { t } else { tcx.rebuild(t, &new) }
}

/// Reads an evaluated value out of the interpreter: its bytes, and what each pointer-sized word that holds a fake
/// address points at (`interp::Word`).
struct Extract<'a> {
    items: &'a [crate::merge::Item],
    queue: &'a [Key],
    /// The memory read so far, by base address (`None` while being read: a cycle).
    memo: FxMap<u64, Option<Rc<CVal>>>,
}

impl Extract<'_> {
    /// The value `bytes`; `mask` (`Cx::value_mask`), when its type is known, tells padding (zeroed: it may hold what
    /// the evaluation left there) and where pointers may be; else every aligned word that holds a fake address is one.
    fn value(&mut self, it: &mut Interp, mut bytes: Vec<u8>, align: u32, mask: Option<&[u8]>) -> R<CVal> {
        use crate::interp::Word;
        let mut ptrs = vec![];
        let places: Vec<usize> = match mask {
            Some(mk) => (0..bytes.len().saturating_sub(7)).filter(|&i| mk[i] == PTR).collect(),
            None => (0..bytes.len() / 8).map(|i| i * 8).collect(),
        };
        for at in places {
            let w = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
            let word = Word::of(w);
            if at % 8 != 0 && !matches!(word, Word::Int(_)) {
                return Err("the value has a pointer at an unaligned offset".into());
            }
            let (t, add) = match word {
                Word::Int(_) => continue,
                Word::Zst(a) => {
                    bytes[at..at + 8].copy_from_slice(&a.to_le_bytes());
                    continue;
                }
                Word::Stack => return Err("the value points into the evaluation's stack".into()),
                Word::Func(f, o) => {
                    let k = self.queue.get(f as usize).ok_or("the value points at an undeclared function")?;
                    (CTarget::Func(k.clone()), o)
                }
                Word::Ro(o) => {
                    let i = self.item(o, true).ok_or("the value points into rodata outside every string")?;
                    let b = it.bytes(crate::interp::ro_addr(i.off), i.len as usize)?;
                    (CTarget::Ro(Rc::new(b)), o - i.off)
                }
                Word::Data(o) => {
                    let i = self.item(o, false).ok_or("the value points into data outside every item")?;
                    let base = crate::interp::data_addr(i.off);
                    match i.kind & crate::merge::ik::KIND_MASK {
                        crate::merge::ik::STATIC => (CTarget::Static(i.who), o - i.off),
                        crate::merge::ik::OWNED => {
                            (CTarget::Own(self.mem(it, base, i.len as usize, i.align)?), o - i.off)
                        }
                        _ => (CTarget::Mem(self.mem(it, base, i.len as usize, i.align)?), o - i.off),
                    }
                }
                Word::Heap(h, o) => {
                    let (n, a) = it.heap_info(h).ok_or("the value points at a freed or unknown allocation")?;
                    (CTarget::Own(self.mem(it, crate::interp::heap_addr(h), n, a)?), o)
                }
            };
            // (The word is a relocation's: its bytes are the target's address in the image, whatever they are here.
            // Zero, so that equal values are equal bytes, whichever evaluation made them.)
            bytes[at..at + 8].fill(0);
            ptrs.push((at as u32, t, add));
        }
        if let Some(mk) = mask {
            for (b, &k) in bytes.iter_mut().zip(mk) {
                if k == PAD {
                    *b = 0;
                }
            }
        }
        Ok(CVal { bytes, align, ptrs })
    }

    /// The item of rodata (`ro`) or data that holds offset `o` (or ends there: a pointer one past the end).
    fn item(&self, o: u32, ro: bool) -> Option<crate::merge::Item> {
        let mine = |i: &&crate::merge::Item| ((i.kind & crate::merge::ik::KIND_MASK) == crate::merge::ik::RO) == ro;
        let items = || self.items.iter().filter(mine);
        items()
            .find(|i| o >= i.off && o - i.off < i.len)
            .or_else(|| items().find(|i| o >= i.off && o - i.off == i.len))
            .copied()
    }

    fn mem(&mut self, it: &mut Interp, base: u64, n: usize, align: u32) -> R<Rc<CVal>> {
        match self.memo.get(&base) {
            Some(Some(v)) => return Ok(v.clone()),
            Some(None) => return Err("the value's memory points at itself".into()),
            None => {}
        }
        self.memo.insert(base, None);
        let bytes = it.bytes(base, n)?;
        let v = Rc::new(self.value(it, bytes, align, None)?);
        self.memo.insert(base, Some(v.clone()));
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::can_place_in_rodata;

    #[test]
    fn rodata_placement_policy_guards_mutability_relocs_ceval_and_overalign() {
        // Pure `const LAYOUT: Layout` (16B, align 8, no relocs, freeze) -> rodata.
        assert!(can_place_in_rodata(true, false, false, 1));
        assert!(can_place_in_rodata(true, false, false, 8));
        assert!(can_place_in_rodata(true, false, false, 16));
        // Over-aligned (> 16B), relocated, interior-mutable (`!freeze`), or const-eval scratch -> data.
        assert!(!can_place_in_rodata(true, false, false, 32));
        assert!(!can_place_in_rodata(true, false, true, 8));
        assert!(!can_place_in_rodata(false, false, false, 8));
        assert!(!can_place_in_rodata(true, true, false, 8));
    }

    #[test]
    fn scratch_reuse_and_clear_installed_restore_unique_const_val_rc_ownership() {
        use super::{CVal, Scratch};
        use std::rc::Rc;

        let v = Rc::new(CVal { bytes: vec![1, 2, 3, 4], align: 4, ptrs: vec![] });
        let id = Rc::as_ptr(&v) as usize;
        let mut sc = Scratch::default();
        sc.stacks.push(vec![0u8; 64]);
        sc.generic.insert((1, 2), true);
        sc.installed.insert(id, (v.clone(), true, 16));
        assert_eq!(Rc::strong_count(&v), 2);

        // `Shard::finish` calls `cx.ceval.reuse()` before `cx.take_garbage()`: the reused `Scratch` takes only
        // modules/stacks/generic and MUST NOT carry `installed`'s `Rc<CVal>` clone across `Out`.
        let reused = sc.reuse();
        assert_eq!(reused.stacks.len(), 1);
        assert_eq!(reused.generic.get(&(1, 2)), Some(&true));
        assert!(reused.installed.is_empty());
        assert_eq!(Rc::strong_count(&v), 2);

        // `Cx::take_garbage` clears `ceval.installed` before asserting `strong_count == 1` on `const_vals`.
        sc.clear_installed();
        assert_eq!(Rc::strong_count(&v), 1);
        drop(reused);
        assert_eq!(Rc::strong_count(&v), 1);
    }

    #[test]
    fn unevaluated_ignores_fn_ptr_and_fn_def_with_uneval_array_params() {
        use super::unevaluated;
        use concorde_ty::consts::{CONST_TAG, ck, tk, ty};
        use concorde_ty::solve_cpu::Tcx;

        let mut ents = vec![[0u32; 4]; ty::N_PRESEEDED as usize];
        ents[ty::UINT0 as usize] = [tk::UINT, 0, 0, 0];
        ents[(ty::UINT0 + 5) as usize] = [tk::UINT, 5, 0, 0];
        let mut tcx = Tcx::from_frozen_tables(&ents, &[0]);
        let uneval_c = tcx.intern_list(&[ck::ERROR, concorde_ty::consts::err::CONST_EXPR, 0, 0]);
        let arr_uneval = tcx.mk(tk::ARRAY, ty::UINT0, uneval_c);
        assert!(unevaluated(&tcx, arr_uneval), "direct array with unevaluated length must still be detected");

        // `fn([u8; SAMPLE_LEN]) -> [u8; 5]` (e.g. `ring::aead::quic::Algorithm::new_mask`):
        let five = tcx.intern_list(&[ck::VALUE, ty::UINT0 + 5, 5, 0]);
        let arr5 = tcx.mk(tk::ARRAY, ty::UINT0, five);
        let sig = tcx.intern_list(&[0, arr_uneval, arr5]);
        let fn_ptr = tcx.mk(tk::FN_PTR, sig, 0);
        assert!(!unevaluated(&tcx, fn_ptr), "FN_PTR layout is fixed 8B regardless of param/ret array lengths");

        let fn_def_args = tcx.intern_list(&[CONST_TAG | uneval_c]);
        let fn_def = tcx.mk(tk::FN_DEF, 1, fn_def_args);
        assert!(!unevaluated(&tcx, fn_def), "FN_DEF is always ZST regardless of const args");
    }

    #[test]
    fn wave136_sized_type_properties_const_eval_values() {
        use super::sized_type_prop_cval;

        let sz = sized_type_prop_cval("SIZE", 8, 8, 8).expect("SIZE for *const ()");
        assert_eq!(sz.bytes, 8u64.to_le_bytes());
        assert_eq!(sz.align, 8);
        assert!(sz.ptrs.is_empty());

        let al = sized_type_prop_cval("ALIGN", 64, 64, 8).expect("ALIGN for 64-byte aligned type");
        assert_eq!(al.bytes, 64u64.to_le_bytes());
        assert_eq!(al.align, 8);

        let al_ty = sized_type_prop_cval("ALIGNMENT", 8, 16, 8).expect("ALIGNMENT");
        assert_eq!(al_ty.bytes, 16u64.to_le_bytes());

        let zst_t = sized_type_prop_cval("IS_ZST", 0, 1, 1).expect("IS_ZST true");
        assert_eq!(zst_t.bytes, vec![1]);
        assert_eq!(zst_t.align, 1);

        let zst_f = sized_type_prop_cval("IS_ZST", 8, 8, 1).expect("IS_ZST false");
        assert_eq!(zst_f.bytes, vec![0]);

        let max_zst = sized_type_prop_cval("MAX_SLICE_LEN", 0, 1, 8).expect("MAX_SLICE_LEN for ZST");
        assert_eq!(max_zst.bytes, u64::MAX.to_le_bytes());

        let max_ptr = sized_type_prop_cval("MAX_SLICE_LEN", 8, 8, 8).expect("MAX_SLICE_LEN for 8B");
        assert_eq!(max_ptr.bytes, ((i64::MAX as u64) / 8).to_le_bytes());

        assert!(sized_type_prop_cval("SIZE", 8, 8, 4).is_none(), "wrong return width must fall through");
        assert!(sized_type_prop_cval("IS_ZST", 0, 1, 8).is_none(), "wrong bool width must fall through");
        assert!(sized_type_prop_cval("LAYOUT", 8, 8, 16).is_none(), "LAYOUT must fall through");
    }
}

/// Pure `CVal` builder for `core::mem::SizedTypeProperties::{SIZE, ALIGN, ALIGNMENT, IS_ZST, MAX_SLICE_LEN}`.
fn sized_type_prop_cval(name: &str, elem_size: u64, elem_align: u32, ret_size: u32) -> Option<CVal> {
    match name {
        "SIZE" if ret_size == 8 => Some(CVal { bytes: elem_size.to_le_bytes().to_vec(), align: 8, ptrs: vec![] }),
        "ALIGN" | "ALIGNMENT" if ret_size == 8 => {
            let a = elem_align.max(1) as u64;
            Some(CVal { bytes: a.to_le_bytes().to_vec(), align: 8, ptrs: vec![] })
        }
        "IS_ZST" if ret_size == 1 => {
            Some(CVal { bytes: vec![u8::from(elem_size == 0)], align: 1, ptrs: vec![] })
        }
        "MAX_SLICE_LEN" if ret_size == 8 => {
            let v = if elem_size == 0 { u64::MAX } else { (i64::MAX as u64) / elem_size };
            Some(CVal { bytes: v.to_le_bytes().to_vec(), align: 8, ptrs: vec![] })
        }
        _ => None,
    }
}
