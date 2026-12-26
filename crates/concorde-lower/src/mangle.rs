//! Rust v0 symbol mangling (`_R..`) for backtrace parity with rustc 1.99 (`docs/LOWER.md`, "Symbols").

use crate::cx::Cx;
use crate::inst::{Key, kind};
use concorde_check::facts::Facts;
use concorde_check::session::Provider;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{ABI_NAMES, CONST_TAG, NONE, ck, fnh, tk, ty};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::{FxMap, Tcx, dyn_parts};
use std::sync::Arc;

/// What naming looks up more than once, per interner (a lowering context, or a finished shard's interner).
#[derive(Default)]
pub struct Cache {
    /// Impl def -> its record in `World::impls`, when the records are not in def order (else a binary search).
    impls: Option<Option<FxMap<u32, u32>>>,
    /// Per owner def: closure-like node -> (the closure-like node around it or `NONE`, its index among those with the
    /// same one: rustc's disambiguator of `DefPathData::Closure`).
    closures: FxMap<u32, Arc<ClosureIx>>,
    /// Defs with a symbol that is not mangled (`#[no_mangle]`, `#[export_name]`, std-internal symbols); `None`: mangled.
    fixed: FxMap<u32, Option<Box<str>>>,
    /// `core::ptr::drop_glue` (`drop_in_place` before it), `std::panicking::catch_unwind`.
    drop_in_place: Option<u32>,
    catch_unwind: Option<u32>,
    /// Cached `krate -> disambiguator` slice built once per `Cx` instead of allocating per `sym_cx` call.
    crate_dis: Option<Arc<[u64]>>,
    /// The mangler's tables, kept between symbols for their memory.
    scratch: Scratch,
}

/// Small-buffer map for per-symbol backreference tables (`Scratch::paths`, `Scratch::types`).
///
/// Most mangled symbols insert `< 24` entries; storing them inline in a `Vec` makes `clear()` a zero-memset `len = 0`
/// store instead of zeroing a previously grown hash table's buckets on every one of ~140k symbols. Spills to `FxMap`
/// only for oversized symbols and only clears `large` after a spill.
struct SmallMap<K, V, const N: usize> {
    small: Vec<(K, V)>,
    large: FxMap<K, V>,
    spilled: bool,
}

impl<K, V, const N: usize> Default for SmallMap<K, V, N> {
    fn default() -> Self {
        Self { small: Vec::new(), large: FxMap::default(), spilled: false }
    }
}

impl<K: Eq + std::hash::Hash, V, const N: usize> SmallMap<K, V, N> {
    #[inline]
    fn clear(&mut self) {
        if self.spilled {
            self.large.clear();
            self.spilled = false;
        }
        self.small.clear();
    }

    #[inline]
    fn get(&self, key: &K) -> Option<&V> {
        if self.spilled {
            self.large.get(key)
        } else {
            self.small.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
    }

    #[inline]
    fn insert(&mut self, key: K, val: V) {
        if self.spilled {
            self.large.insert(key, val);
            return;
        }
        if let Some((_, v)) = self.small.iter_mut().find(|(k, _)| *k == key) {
            *v = val;
            return;
        }
        if self.small.len() < N {
            self.small.push((key, val));
        } else {
            self.large.reserve(N + 1);
            for (k, v) in self.small.drain(..) {
                self.large.insert(k, v);
            }
            self.large.insert(key, val);
            self.spilled = true;
        }
    }
}

#[derive(Default)]
struct Scratch {
    out: String,
    paths: SmallMap<(u32, u32, u64), usize, 24>,
    types: SmallMap<u32, usize, 24>,
    bufs: Vec<Vec<u32>>,
}

/// Closure-like node -> (the closure-like node around it or `NONE`, its index among those with the same one).
type ClosureIx = FxMap<u32, (u32, u32)>;

/// A symbol longer than this is cut back to its def path without arguments.
const MAX_LEN: usize = 512;
const MAX_DEPTH: u32 = 200;

/// rustc's order of core's auto traits in a `dyn` type (by their `DefPathHash`, read off rustc's symbols); other auto
/// traits follow, by def.
const AUTO_ORDER: [&str; 5] = [
    "core::marker::Unpin",
    "core::marker::Send",
    "core::panic::unwind_safe::RefUnwindSafe",
    "core::panic::unwind_safe::UnwindSafe",
    "core::marker::Sync",
];

/// What naming reads: the interner that holds the instances' arguments, its cache, and the tables every lowering context
/// shares.
pub struct SymCx<'c, 'a> {
    pub tcx: &'c mut Tcx,
    pub mangle: &'c mut Cache,
    pub f: &'a Facts,
    pub w: &'a World,
    pub prov: Provider<'a>,
    /// Closure stand-in def -> (owner, node), and the typed bodies (`Session::closures`, `Session::typed`).
    pub closures: &'c FxMap<u32, (u32, u32)>,
    pub typed: &'c FxMap<u32, Arc<TypedBody>>,
    /// Bodies of another world (`Session::lazy`), for owners `typed` does not have.
    pub lazy: Option<&'c concorde_check::remap::LazyBodies>,
    /// On-demand checked `std`/registry bodies & deterministic closure table (`Session::on_demand`).
    pub on_demand: Option<&'c concorde_check::on_demand::OnDemand>,
    pub fn_once: u32,
    pub panic_handler: Option<u32>,
    pub user_krate: u32,
    pub sym_prefix: &'static str,
    /// Precomputed crate disambiguator table indexed by `krate` (`0` for std/undisambiguated crates), replacing an
    /// O(n_crates) linear scan over `libs` on every crate root in every mangled symbol.
    pub crate_dis: &'c [u64],
    /// Build-wide shared caches (used lock-free for `ab::HEADER` fast-exit in `fixed_symbol_uncached`).
    pub sh: &'c crate::shared::Shared,
}

/// Builds a flat `krate -> disambiguator` lookup slice sized to `n_krates` (O(1) indexing in `Mangler::path_uncached`).
pub(crate) fn build_crate_dis(libs: &[crate::inst::LibKrate], n_krates: usize) -> Box<[u64]> {
    let mut len = n_krates;
    for l in libs {
        if l.krate != u32::MAX {
            len = len.max(l.krate as usize + 1);
        }
    }
    let mut v = vec![0u64; len];
    for l in libs {
        if let Some(slot) = v.get_mut(l.krate as usize) {
            *slot = l.disambiguator;
        }
    }
    v.into_boxed_slice()
}

impl Cx<'_> {
    /// The symbol of instance `key` (`SymCx::symbol`).
    pub fn symbol(&mut self, key: &Key) -> Box<str> {
        self.sym_cx(|s| s.symbol(key))
    }

    /// The symbol of fn or static `def` when it is not mangled (`SymCx::fixed_symbol`: `#[no_mangle]`,
    /// `#[export_name]`).
    pub fn fixed_symbol(&mut self, def: u32) -> Option<Box<str>> {
        self.sym_cx(|s| s.fixed_symbol(def))
    }

    pub(crate) fn sym_cx<T>(&mut self, f: impl FnOnce(&mut SymCx) -> T) -> T {
        let (closures, typed, lazy, on_demand) = (
            self.sess.closures.clone(),
            self.sess.typed.clone(),
            self.sess.lazy.clone(),
            self.sess.on_demand.clone(),
        );
        let prov = *self.prov_ref();
        let crate_dis = Arc::clone(
            self.mangle
                .crate_dis
                .get_or_insert_with(|| build_crate_dis(&self.libs, prov.refs.corpus.specs.len()).into()),
        );
        let sh = self.sh.clone();
        let sym_prefix = self.sym_prefix();
        let mut s = SymCx {
            tcx: &mut self.lc.tcx.solver.tcx,
            mangle: &mut self.mangle,
            f: self.f,
            w: self.w,
            prov,
            closures: &closures,
            typed: &typed,
            lazy: lazy.as_deref(),
            on_demand: on_demand.as_deref(),
            fn_once: self.sess.lang.fn_once,
            panic_handler: self.panic_handler,
            user_krate: self.user_krate,
            sym_prefix,
            crate_dis: &crate_dis,
            sh: &sh,
        };
        f(&mut s)
    }
}

impl<'a> SymCx<'_, 'a> {
    /// Closure stand-in def -> `(owner, node)`, checking both eager `closures` and `on_demand`.
    #[inline]
    fn closure(&self, def: u32) -> Option<(u32, u32)> {
        self.closures.get(&def).copied().or_else(|| self.on_demand?.closure(def))
    }

    /// The typed body of `def` (`Session::body` + `OnDemand::materialize_if_checked`).
    fn body(&mut self, def: u32) -> Option<Arc<TypedBody>> {
        if let Some(tb) = self.typed.get(&def) {
            return Some(tb.clone());
        }
        if let Some(tb) = self.lazy.and_then(|l| l.get(def)) {
            return Some(tb);
        }
        self.on_demand?.materialize_if_checked(def, self.tcx)
    }

    /// The symbol of instance `key` as the target object format's symbol table spells it (`"_"` prefix on Mach-O,
    /// unprefixed on ELF).
    pub fn symbol(&mut self, key: &Key) -> Box<str> {
        if key.kind == kind::ITEM
            && !key.inh
            && let Some(s) = self.fixed_symbol(key.def)
        {
            return s;
        }
        if key.kind == kind::ITEM && !key.inh && self.is_rust_try(key) {
            return format!("{}__rust_try", self.sym_prefix).into_boxed_str();
        }
        let mut m = Mangler::new(self);
        m.instance(key);
        if m.over {
            // A symbol past the bounds: its def path alone.
            m.reset();
            m.instance(&Key { kind: key.kind, def: key.def, args: Vec::new(), inh: key.inh });
        }
        // A copy for a crate of other overflow checks (`Key::inh`) is a function of its own, as rustc's copy in that
        // crate is (a suffix, as LLVM's `.llvm.N`, which demanglers leave out).
        if key.inh {
            m.sc.out.push_str(".inh");
        }
        let s: Box<str> = m.sc.out.as_str().into();
        m.done();
        s
    }

    /// An instance of `std::panicking::catch_unwind` the user crate instantiates (its arguments name a type of it): in
    /// rustc's build, std's optimized MIR of the generic `std::panic::catch_unwind` has it inlined, and the
    /// `catch_unwind` intrinsic it calls is a function of its own in the user's code, `__rust_try`, at this frame's
    /// place between `do_call` and `std::panic::catch_unwind`. Instances std itself makes keep their name (rustc's
    /// line tables name the inlined frame).
    fn is_rust_try(&mut self, key: &Key) -> bool {
        let f = self.f;
        let ct = *self.mangle.catch_unwind.get_or_insert_with(|| f.lookup("std::panicking::catch_unwind"));
        if key.def != ct || key.args.is_empty() {
            return false;
        }
        let mut stack: Vec<u32> = key.args.clone();
        let mut kids = vec![];
        for _ in 0..256 {
            let Some(t) = stack.pop() else { return false };
            let e = self.ent(t);
            if matches!(e[0], tk::ADT | tk::CLOSURE | tk::FN_DEF | tk::FOREIGN) {
                let d = match self.closure(e[1]) {
                    Some((owner, _)) => owner,
                    None => e[1],
                };
                if f.krate.get(d as usize) == Some(&self.user_krate) {
                    return true;
                }
            }
            if e[0] != 0 {
                kids.clear();
                self.tcx.kids(t, &mut kids);
                stack.extend(kids.iter().copied().filter(|&k| k & CONST_TAG == 0));
            }
        }
        false
    }

    /// The symbol of fn `def` when it is not mangled: `#[no_mangle]` and `#[export_name]` fns, std-internal symbols
    /// (rustc names them `__rustc::name`), the program's `#[panic_handler]` (`__rustc::rust_begin_unwind`) and the
    /// personality.
    fn fixed_symbol(&mut self, def: u32) -> Option<Box<str>> {
        // Lock-free O(1) fast-exit before touching the per-shard `fixed` FxMap for the 99.9% of mangled defs whose
        // header attributes are already cached in `Shared::attrs`.
        if self.panic_handler != Some(def) && (def as usize) < self.w.defs.len() {
            use crate::shared::ab;
            const FIXED_MASK: u32 = ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_UNSAFE | ab::H_STD_INTERNAL;
            if let Some(bits) = self.sh.attr_bits_if_known(def, ab::HEADER)
                && bits & FIXED_MASK == 0
                && self.def_name(def) != "rust_eh_personality"
            {
                return None;
            }
        }
        if let Some(s) = self.mangle.fixed.get(&def) {
            return s.clone();
        }
        let s = if (def as usize) < self.w.defs.len() { self.fixed_symbol_uncached(def) } else { None };
        self.mangle.fixed.insert(def, s.clone());
        s
    }

    fn fixed_symbol_uncached(&mut self, def: u32) -> Option<Box<str>> {
        let pfx = self.sym_prefix;
        let internal = |name: &str| format!("{pfx}_RNvC7___rustc{}", ident_text(name)).into_boxed_str();
        if self.panic_handler == Some(def) {
            return Some(internal("rust_begin_unwind"));
        }
        if !matches!(self.w.kind(def), dk::FN | dk::ASSOC_FN | dk::STATIC) {
            return None;
        }
        let name = self.def_name(def);
        if name == "rust_eh_personality" {
            return Some(crate::cx::obj_symbol(pfx, name).into_boxed_str());
        }
        // Fast-exit when `Shared::attrs` already cached this def's header attributes (populated during `Shard::finish`)
        // and none of the fixed-symbol attributes are present, avoiding a redundant AST child walk per kept fn.
        {
            use crate::shared::ab;
            const FIXED_MASK: u32 = ab::H_NO_MANGLE | ab::H_EXPORT_NAME | ab::H_UNSAFE | ab::H_STD_INTERNAL;
            if let Some(bits) = self.sh.attr_bits_if_known(def, ab::HEADER)
                && bits & FIXED_MASK == 0
            {
                return None;
            }
        }
        // The item's outer attributes, in one pass (`item_attr_node`'s walk).
        let ast = &self.prov.refs.corpus.parsed.ast;
        let node = self.w.defs[def as usize].node as usize;
        if node >= ast.n_nodes {
            return None;
        }
        let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
        let (mut no_mangle, mut export, mut internal_sym) = (false, None, false);
        let (end, mut c) = (node + size[node] as usize, node + 1);
        while c < end {
            if concorde_syntax::ast::kind_of(head[c]) == concorde_syntax::ast::ATTR {
                match self.f.syms.get(payload[c] as usize).map(|s| s.as_str()) {
                    Some("no_mangle") => no_mangle = true,
                    Some("rustc_std_internal_symbol") => internal_sym = true,
                    // `#[export_name = ".."]`, and both inside `#[unsafe(..)]`.
                    Some("export_name" | "unsafe") => {
                        let t = self.attr_node_text(c).unwrap_or_default();
                        if crate::cx::parse_attr_flag(&t, "no_mangle") {
                            no_mangle = true;
                        }
                        if let Some(val) = crate::cx::parse_attr_str(&t, "export_name") {
                            export = Some(val);
                        }
                    }
                    _ => {}
                }
            }
            c += size[c].max(1) as usize;
        }
        if let Some(x) = export {
            Some(crate::cx::obj_symbol(pfx, &x).into_boxed_str())
        } else if no_mangle {
            Some(crate::cx::obj_symbol(pfx, name).into_boxed_str())
        } else if internal_sym {
            Some(internal(name))
        } else {
            None
        }
    }

    /// The closure-like expressions around closure-like node `node` of `owner`'s body and itself, outermost first, as
    /// their indices among their siblings (`{closure#N}` per level). Returned on the stack (`(buf, len)`) to avoid
    /// a heap allocation per closure symbol.
    fn closure_chain(&mut self, owner: u32, node: u32) -> ([u32; 64], usize) {
        let ix = match self.mangle.closures.get(&owner) {
            Some(ix) => ix.clone(),
            None => {
                let mut ix: FxMap<u32, (u32, u32)> = FxMap::default();
                if let Some(tb) = self.body(owner) {
                    let b = &tb.body;
                    let mut count: FxMap<u32, u32> = FxMap::default();
                    // Nodes are in source order (a node before its children), as rustc creates closures' defs.
                    for n in 0..b.kind.len() as u32 {
                        if concorde_check::coroutine::is_closure_like(b, n) {
                            let p = concorde_check::coroutine::closure_like_of(b, n).unwrap_or(NONE);
                            let c = count.entry(p).or_insert(0);
                            ix.insert(n, (p, *c));
                            *c += 1;
                        }
                    }
                }
                let ix = Arc::new(ix);
                self.mangle.closures.insert(owner, ix.clone());
                ix
            }
        };
        let mut chain = [0u32; 64];
        let mut len = 0usize;
        let mut n = node;
        while let Some(&(p, i)) = ix.get(&n) {
            if len >= chain.len() {
                break;
            }
            chain[len] = i;
            len += 1;
            if p == NONE {
                break;
            }
            n = p;
        }
        chain[..len].reverse();
        (chain, len)
    }

    fn impl_rec(&mut self, imp: u32) -> Option<concorde_ty::solve_cpu::world::ImplRec> {
        let w = self.w;
        let map = self.mangle.impls.get_or_insert_with(|| {
            (!w.impls.is_sorted_by_key(|r| r.def))
                .then(|| w.impls.iter().enumerate().map(|(i, r)| (r.def, i as u32)).collect::<FxMap<u32, u32>>())
        });
        match map {
            Some(map) => map.get(&imp).map(|&i| w.impls[i as usize]),
            None => w.impls.binary_search_by_key(&imp, |r| r.def).ok().map(|i| w.impls[i]),
        }
    }

    /// The entry of type `t` (`[kind, a, b, flags]`; kind 0 for what is not a type of this interner, such as the
    /// layout's pattern types).
    fn ent(&self, t: u32) -> [u32; 4] {
        if t == 0 || t & CONST_TAG != 0 || t as usize >= self.tcx.n_ents() { [0; 4] } else { self.tcx.ent(t) }
    }

    /// The name of `def` (its last path segment).
    fn def_name(&self, def: u32) -> &'a str {
        let n = self.w.defs.get(def as usize).map_or(0, |d| d.name);
        let f: &'a Facts = self.f;
        f.syms.get(n as usize).map_or("", |s| s.as_str())
    }

    /// The text of the `ATTR` node `c` of the header AST (its tokens joined).
    fn attr_node_text(&self, c: usize) -> Option<String> {
        let ast = &self.prov.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = self.prov.ex;
        let mut text = String::new();
        for t in lo..hi.min(lo + 64) {
            text.push_str(&String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)));
        }
        Some(text)
    }

    /// The name of the crate that defines `def`.
    fn crate_name_of(&self, def: u32) -> &'a str {
        let k = self.f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
        let corpus: &'a concorde_resolve::harness::Corpus = self.prov.refs.corpus;
        corpus.specs.get(k as usize).map_or("unknown", |s| s.name.as_str())
    }
}

/// `<length>[_]<name>` (v0's undisambiguated identifier; the `_` separates a name that starts with a digit or `_`).
fn ident_text(name: &str) -> String {
    let sep = if name.starts_with(|c: char| c == '_' || c.is_ascii_digit()) { "_" } else { "" };
    format!("{}{sep}{name}", name.len())
}

/// Where the mangled part starts (after `__R`): backreferences count from here.
const START: usize = 3;

struct Mangler<'m, 'c, 'a> {
    cx: &'m mut SymCx<'c, 'a>,
    /// The output (`sc.out`), the paths and types written so far (where they start, for backreferences) and spare
    /// argument buffers.
    sc: Scratch,
    depth: u32,
    over: bool,
    /// Bound regions below the type being written (`concorde_ty::binder`): `(variable, steps)` relative to it, the
    /// variable numbered over every binder entered so far (outermost first); `nbound` of them are bound.
    act: Vec<(u32, Vec<u32>)>,
    nbound: u32,
    /// The same for the arguments of the path being written (`path_with`).
    pact: Vec<(u32, Vec<u32>)>,
}

/// Bound regions below a type: `(variable, steps)` relative to it (`SymCx::act`).
type Bound = [(u32, Vec<u32>)];

/// The bound regions of kid `i` of a type whose bound regions are `here`.
fn kid_steps(here: &Bound, i: u32) -> Vec<(u32, Vec<u32>)> {
    here.iter().filter(|(_, s)| s.len() > 1 && s[0] == i).map(|(v, s)| (*v, s[1..].to_vec())).collect()
}

/// The variable bound at region slot `slot` of a type whose bound regions are `here`.
fn slot_var(here: &Bound, slot: u32) -> Option<u32> {
    here.iter().find(|(_, s)| s[..] == [slot]).map(|e| e.0)
}

/// The key of a path among those written: its def and a hash of its arguments (with their count).
fn path_key(def: u32, args: &[u32]) -> (u32, u32, u64) {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::hash::BuildHasherDefault::<concorde_ty::solve_cpu::tcx::Fx>::default().build_hasher();
    for &a in args {
        h.write_u32(a);
    }
    (def, args.len() as u32, h.finish())
}

impl<'m, 'c, 'a> Mangler<'m, 'c, 'a> {
    fn new(cx: &'m mut SymCx<'c, 'a>) -> Self {
        let sc = std::mem::take(&mut cx.mangle.scratch);
        let mut m = Mangler { cx, sc, depth: 0, over: false, act: vec![], nbound: 0, pact: vec![] };
        m.reset();
        m
    }

    fn reset(&mut self) {
        self.sc.out.clear();
        self.sc.out.push_str(self.cx.sym_prefix);
        self.sc.out.push_str("_R");
        self.sc.paths.clear();
        self.sc.types.clear();
        self.depth = 0;
        self.over = false;
        self.act.clear();
        self.nbound = 0;
        self.pact.clear();
    }

    /// `L <index>` of a bound region (variable `v`): rustc's v0 counts from the innermost bound lifetime, from 1.
    fn lifetime(&mut self, v: Option<u32>) {
        self.sc.out.push('L');
        self.push_int62(v.map_or(0, |v| (self.nbound - v) as u64));
    }

    /// `G <count - 1>` of a binder with `count` lifetimes (none for 0).
    fn binder(&mut self, count: u32) {
        if count > 0 {
            self.sc.out.push('G');
            self.push_int62(count as u64 - 1);
        }
    }

    /// Writes `f` with `act` set to kid `i`'s bound regions (of a type whose bound regions are `here`).
    fn at_kid(&mut self, here: &Bound, i: u32, f: impl FnOnce(&mut Self)) {
        let kid = if here.is_empty() { vec![] } else { kid_steps(here, i) };
        self.act = kid;
        f(self);
        self.act.clear();
    }

    /// Gives the tables back to the context.
    fn done(self) {
        self.cx.mangle.scratch = self.sc;
    }

    /// The elements of list `l` (in a spare buffer: give it back with `give`).
    fn take_list(&mut self, l: u32) -> Vec<u32> {
        let mut b = self.sc.bufs.pop().unwrap_or_default();
        b.clear();
        b.extend_from_slice(self.cx.tcx.list(l));
        b
    }

    fn give(&mut self, b: Vec<u32>) {
        self.sc.bufs.push(b);
    }

    fn instance(&mut self, key: &Key) {
        match key.kind {
            kind::CLOSURE | kind::CORO | kind::CORO_SHIM | kind::CORO_MOVE | kind::CORO_MOVE_SHIM => {
                self.closure_path(key.def, &key.args)
            }
            // `core::ptr::drop_glue::<T>` (the `drop_glue` lang item, which rustc replaces with the type's glue).
            kind::DROP => {
                let f = self.cx.f;
                let dip = *self.cx.mangle.drop_in_place.get_or_insert_with(|| {
                    let g = f.lookup("core::ptr::drop_glue");
                    if g == u32::MAX { f.lookup("core::ptr::drop_in_place") } else { g }
                });
                if dip == u32::MAX {
                    self.sc.out.push_str("C4core");
                } else {
                    self.path(dip, &[key.def]);
                }
            }
            kind::CTOR => {
                self.sc.out.push_str("Nc");
                self.path(key.def, &key.args);
                self.ident(0, "");
            }
            kind::ANON_CONST => {
                self.sc.out.push_str("Nk");
                self.path(key.def, key.args.get(1..).unwrap_or(&[]));
                self.ident(0, "");
            }
            kind::REIFY => self.reify(key),
            kind::TRACK | kind::VIRT | kind::VSHIM | kind::ABI_SHIM => {
                self.sc.out.push_str("NS");
                self.path(key.def, &key.args);
                let tag = match key.kind {
                    kind::VSHIM => "vtable",
                    kind::ABI_SHIM => "abi",
                    _ => "reify",
                };
                self.ident(0, tag);
            }
            kind::ONCE
                if key.args.first().is_some_and(|&t| {
                    let k = self.cx.ent(t)[0];
                    k != tk::FN_PTR && ((k != tk::CLOSURE && k != tk::FN_DEF) || self.cx.def_name(key.def) == "call_once")
                }) =>
            {
                self.sc.out.push_str("NS");
                self.path(key.def, &key.args);
                self.ident(0, "vtable");
            }
            _ => self.path(key.def, &key.args),
        }
    }

    fn reify(&mut self, key: &Key) {
        let once = self.cx.fn_once;
        match self.closure_inputs(key.def, &key.args) {
            Some(inputs) if once != NONE && once != 0 => {
                // `N v Y <closure> <FnOnce<inputs>> call_once`, the closure printed as its path.
                self.sc.out.push_str("NvY");
                self.closure_path(key.def, &key.args);
                let tup = self.cx.tcx.tuple(&inputs);
                self.path(once, &[concorde_ty::consts::ty::ERROR, tup]);
                self.ident(0, "call_once");
            }
            _ => self.closure_path(key.def, &key.args),
        }
    }

    /// The parameter types of closure `def` with its owner's arguments `args`.
    fn closure_inputs(&mut self, def: u32, args: &[u32]) -> Option<Vec<u32>> {
        let (owner, node) = self.cx.closure(def)?;
        let tb = self.cx.body(owner)?;
        let c = tb.closures.iter().find(|c| c.node == node)?;
        Some(c.params.iter().map(|&p| self.cx.tcx.subst(p, args)).collect())
    }

    fn push_int62(&mut self, x: u64) {
        const DIGITS: &[u8; 62] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        if x > 0 {
            let mut v = x - 1;
            let mut buf = [0u8; 16];
            let mut i = buf.len();
            loop {
                i -= 1;
                buf[i] = DIGITS[(v % 62) as usize];
                v /= 62;
                if v == 0 {
                    break;
                }
            }
            self.sc.out.push_str(std::str::from_utf8(&buf[i..]).unwrap_or(""));
        }
        self.sc.out.push('_');
    }

    fn backref(&mut self, at: usize) {
        self.sc.out.push('B');
        self.push_int62((at - START) as u64);
    }

    #[inline]
    fn push_usize(&mut self, mut v: usize) {
        let mut buf = [0u8; 20];
        let mut i = buf.len();
        loop {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        // SAFETY: `buf[i..]` contains strictly ASCII digits `'0'..='9'`.
        self.sc.out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
    }

    #[inline]
    fn push_hex_u128(&mut self, mut v: u128) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 33];
        let mut i = buf.len() - 1;
        buf[i] = b'_';
        loop {
            i -= 1;
            buf[i] = HEX[(v & 0xf) as usize];
            v >>= 4;
            if v == 0 {
                break;
            }
        }
        // SAFETY: `buf[i..]` contains strictly lowercase ASCII hex digits and `'_'`.
        self.sc.out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
    }

    /// `[s<dis - 1>]<identifier>`.
    fn ident(&mut self, dis: u64, name: &str) {
        if dis > 0 {
            self.sc.out.push('s');
            self.push_int62(dis - 1);
        }
        let name = name.strip_prefix("r#").unwrap_or(name);
        self.push_usize(name.len());
        if name.starts_with(|c: char| c == '_' || c.is_ascii_digit()) {
            self.sc.out.push('_');
        }
        self.sc.out.push_str(name);
    }

    /// Past the bounds: the caller falls back to a shorter name.
    fn bounded(&mut self) -> bool {
        if self.sc.out.len() > MAX_LEN || self.depth > MAX_DEPTH {
            self.over = true;
        }
        self.over
    }

    /// The path of `def` with its generic arguments `args` (the parents' first), cached for backreferences.
    fn path(&mut self, def: u32, args: &[u32]) {
        if self.bounded() {
            self.sc.out.push_str("C1x");
            return;
        }
        let key = path_key(def, args);
        if let Some(&at) = self.sc.paths.get(&key) {
            self.backref(at);
            return;
        }
        let at = self.sc.out.len();
        self.depth += 1;
        self.path_uncached(def, args);
        self.depth -= 1;
        self.sc.paths.insert(key, at);
    }

    fn path_uncached(&mut self, def: u32, args: &[u32]) {
        // Bound regions in this path's arguments (`ty_bound`), for this path only.
        let here = std::mem::take(&mut self.pact);
        let w = self.cx.w;
        if def as usize >= w.defs.len() {
            return self.closure_path(def, args);
        }
        let k = w.kind(def);
        let parent = w.parent(def);
        if parent == NONE {
            self.sc.out.push('C');
            let name = self.cx.crate_name_of(def);
            // The crate's disambiguator (its `-C metadata`; none for the std graph's crates).
            let k = self.cx.f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
            let dis = self.cx.crate_dis.get(k as usize).copied().unwrap_or(0);
            self.ident(dis, name);
            return;
        }
        if k == dk::IMPL {
            return self.impl_path(def, args);
        }
        // The parent's arguments come first; a trait's `Self` is not printed among its own.
        let np = match k {
            dk::VARIANT | dk::FIELD => args.len(),
            dk::TRAIT => 0,
            _ if w.generics_parent(def) != NONE => (w.gen_total[parent as usize] as usize).min(args.len()),
            _ => 0,
        };
        let skip = np + (k == dk::TRAIT && !args.is_empty()) as usize;
        let own = self.own_args(def, args, skip);
        // Bound regions in the arguments or lifetime parameters of this path: every lifetime argument is written
        // (erased ones as `L_`), as rustc does when one is not erased.
        let lts = if here.iter().any(|(_, st)| st.len() == 1) {
            self.cx.f.lifetimes.get(&def).copied().unwrap_or(0)
        } else {
            0
        };
        if own > skip || lts > 0 {
            self.sc.out.push('I');
            self.path(def, &args[..np]);
            for i in 0..lts as u32 {
                self.lifetime(slot_var(&here, concorde_ty::binder::R | i));
            }
            for (i, &a) in args.iter().enumerate().take(own).skip(skip) {
                self.at_kid(&here, i as u32, |m| m.arg(a));
            }
            self.sc.out.push('E');
            return;
        }
        let ns = match k {
            dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC | dk::FIELD => 'v',
            _ => 't',
        };
        self.sc.out.push('N');
        self.sc.out.push(ns);
        let mut p = parent;
        if w.kind(p) == dk::FOREIGN_MOD {
            p = w.parent(p);
        }
        // A trait's own item with the trait's arguments: `<Self as Trait<..>>::item`.
        if w.kind(p) == dk::TRAIT && np > 0 && np == w.gen_total[p as usize] as usize {
            self.sc.out.push('Y');
            self.ty(args[0]);
            self.path(p, &args[..np]);
        } else {
            self.path(p, &args[..np]);
        }
        let name = self.cx.def_name(def);
        self.ident(0, name);
    }

    /// The end of the arguments of `def` to print: `args[skip..end]` are its own, without the trailing ones equal to
    /// their defaults (rustc's `own_args_no_defaults`).
    fn own_args(&mut self, def: u32, args: &[u32], skip: usize) -> usize {
        let mut end = args.len();
        if end <= skip {
            return skip;
        }
        let f = self.cx.f;
        let Some(pds) = f.param_defs.get(&def) else { return end };
        while end > skip {
            let i = (end - 1) as u32;
            let Some(&pd) = pds.iter().find(|&&d| f.param_index.get(&d) == Some(&i)) else { break };
            let Some(&dt) = f.param_default.get(&pd) else { break };
            let d = self.cx.tcx.subst(dt, args);
            if d != args[end - 1] {
                break;
            }
            end -= 1;
        }
        end
    }

    /// `M <parent> <self type>` (inherent) or `X <parent> <self type> <trait path>`.
    fn impl_path(&mut self, imp: u32, args: &[u32]) {
        let w = self.cx.w;
        let parent = w.parent(imp);
        let Some(rec) = self.cx.impl_rec(imp) else {
            self.sc.out.push('M');
            self.path(parent, &[]);
            self.sc.out.push('p');
            return;
        };
        let n = (w.gen_total[imp as usize] as usize).min(args.len());
        let iargs = &args[..n];
        let st = self.cx.tcx.subst(rec.self_ty, iargs);
        let is_trait = rec.trait_def != NONE && rec.tref != 0;
        self.sc.out.push(if is_trait { 'X' } else { 'M' });
        self.path(parent, &[]);
        self.ty(st);
        if is_trait {
            let tl = self.take_list(rec.tref);
            let mut ta = self.sc.bufs.pop().unwrap_or_default();
            ta.clear();
            ta.reserve(tl.len());
            for &x in &tl {
                ta.push(self.cx.tcx.subst(x, iargs));
            }
            self.give(tl);
            self.path(rec.trait_def, &ta);
            self.give(ta);
        }
    }

    fn closure_path(&mut self, def: u32, args: &[u32]) {
        let Some((owner, node)) = self.cx.closure(def) else {
            self.sc.out.push_str("C7closure");
            return;
        };
        let (mut chain, mut len) = self.cx.closure_chain(owner, node);
        if len == 0 {
            chain[0] = 0;
            len = 1;
        }
        for _ in 0..len {
            self.sc.out.push_str("NC");
        }
        self.path(owner, args);
        for &i in &chain[..len] {
            self.ident(i as u64, "");
        }
    }

    fn arg(&mut self, a: u32) {
        if a & CONST_TAG != 0 && a != u32::MAX {
            self.sc.out.push('K');
            self.konst(a & !CONST_TAG);
        } else {
            self.ty(a);
        }
    }

    /// Writes `ty(x)` with `act` set to kid `i`'s bound regions when `here` is non-empty.
    fn kid_ty(&mut self, here: &Bound, i: u32, x: u32) {
        if here.is_empty() {
            self.ty(x);
        } else {
            self.at_kid(here, i, |m| m.ty(x));
        }
    }

    fn ty(&mut self, t: u32) {
        let e = self.cx.ent(t);
        let k = e[0];
        let mut here = std::mem::take(&mut self.act);
        let outer = self.nbound;
        let mut count = 0;
        if matches!(k, tk::FN_PTR | tk::DYN) && e[2] != 0 {
            let words = self.take_list(e[2]);
            for (v, st) in concorde_ty::binder::entries(&words) {
                here.push((outer + v, st.to_vec()));
                count = count.max(v + 1);
            }
            self.give(words);
        }
        let is_bound = !here.is_empty();
        if !is_bound {
            let basic = match k {
                tk::BOOL => "b",
                tk::CHAR => "c",
                tk::STR => "e",
                tk::NEVER => "z",
                tk::INT => ["a", "s", "l", "x", "n", "i"].get(e[1] as usize).copied().unwrap_or("p"),
                tk::UINT => ["h", "t", "m", "y", "o", "j"].get(e[1] as usize).copied().unwrap_or("p"),
                tk::FLOAT => ["C3f16", "f", "d", "C4f128"].get(e[1] as usize).copied().unwrap_or("p"),
                tk::TUPLE if self.cx.tcx.list(e[1]).is_empty() => "u",
                tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ARRAY | tk::SLICE | tk::TUPLE
                | tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::FOREIGN | tk::FN_PTR | tk::DYN => "",
                _ => "p",
            };
            if !basic.is_empty() {
                self.sc.out.push_str(basic);
                return;
            }
            if let Some(&at) = self.sc.types.get(&t) {
                self.backref(at);
                return;
            }
        }
        if self.bounded() {
            self.sc.out.push('p');
            return;
        }
        let at = self.sc.out.len();
        self.depth += 1;
        match k {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
                self.sc.out.push(match k {
                    tk::REF => 'R',
                    tk::REF_MUT => 'Q',
                    tk::PTR_CONST => 'P',
                    _ => 'O',
                });
                if is_bound
                    && matches!(k, tk::REF | tk::REF_MUT)
                    && let Some(v) = slot_var(&here, concorde_ty::binder::R)
                {
                    self.lifetime(Some(v));
                }
                self.kid_ty(&here, 0, e[1]);
            }
            tk::ARRAY => {
                self.sc.out.push('A');
                self.kid_ty(&here, 0, e[1]);
                self.konst(e[2]);
            }
            tk::SLICE => {
                self.sc.out.push('S');
                self.kid_ty(&here, 0, e[1]);
            }
            tk::TUPLE => {
                self.sc.out.push('T');
                let l = self.take_list(e[1]);
                for (i, &x) in l.iter().enumerate() {
                    self.kid_ty(&here, i as u32, x);
                }
                self.give(l);
                self.sc.out.push('E');
            }
            tk::ADT | tk::FN_DEF => {
                let a = self.take_list(e[2]);
                if is_bound {
                    self.pact = here;
                    self.path_uncached(e[1], &a);
                    self.pact.clear();
                } else {
                    self.path(e[1], &a);
                }
                self.give(a);
            }
            tk::CLOSURE => {
                let a = self.take_list(e[2]);
                self.closure_path(e[1], &a[..a.len().saturating_sub(3)]);
                self.give(a);
            }
            tk::FOREIGN => self.path(e[1], &[]),
            tk::FN_PTR => {
                self.nbound += count;
                self.fn_sig(e[1], is_bound.then_some((here.as_slice(), count)));
            }
            tk::DYN => {
                self.nbound += count;
                self.dyn_ty(e[1], is_bound.then_some((here.as_slice(), count)));
            }
            _ => self.sc.out.push('p'),
        }
        self.depth -= 1;
        if is_bound {
            self.nbound = outer;
        } else {
            self.sc.types.insert(t, at);
        }
    }

    /// `D [G<count - 1>] <principal [bindings]> <autos> E <region bound>`.
    fn dyn_ty(&mut self, list: u32, bound: Option<(&Bound, u32)>) {
        let l = self.take_list(list);
        let p = dyn_parts(&l);
        self.sc.out.push('D');
        if let Some((_, count)) = bound {
            self.binder(count);
        }
        if p.principal != NONE && p.principal != 0 {
            let nargs = p.args.len() as u32;
            let mut pargs = self.sc.bufs.pop().unwrap_or_default();
            pargs.clear();
            pargs.push(ty::ERROR);
            pargs.extend_from_slice(&l[p.args.clone()]);
            if let Some((here, _)) = bound {
                let r = concorde_ty::binder::R;
                self.pact = here
                    .iter()
                    .filter_map(|(v, st)| match st[0] {
                        s0 if s0 & r == 0 && s0 < nargs => {
                            let mut st = st.clone();
                            st[0] += 1;
                            Some((*v, st))
                        }
                        s0 if s0 & r != 0 && s0 != concorde_ty::binder::R_BOUND && st.len() == 1 => {
                            Some((*v, st.clone()))
                        }
                        _ => None,
                    })
                    .collect();
                self.path_uncached(p.principal, &pargs);
                self.pact.clear();
            } else {
                self.path(p.principal, &pargs);
            }
            self.give(pargs);
            for (j, b) in l[p.binds.clone()].chunks(2).enumerate() {
                self.sc.out.push('p');
                let name = self.cx.def_name(b[0]);
                self.ident(0, name);
                let term = b[1];
                match bound {
                    Some((here, _)) => self.at_kid(here, nargs + j as u32, |m| m.arg(term)),
                    None => self.arg(term),
                }
            }
        }
        let auto_slice = &l[p.autos.clone()];
        if auto_slice.len() == 1 {
            self.path(auto_slice[0], &[]);
        } else if auto_slice.len() > 1 {
            let mut autos: Vec<(usize, u32)> = auto_slice
                .iter()
                .map(|&d| {
                    let path = self.cx.f.paths.get(d as usize).map_or("", |s| s.as_str());
                    (AUTO_ORDER.iter().position(|&a| a == path).unwrap_or(AUTO_ORDER.len()), d)
                })
                .collect();
            autos.sort_unstable();
            for (_, d) in autos {
                self.path(d, &[]);
            }
        }
        self.give(l);
        self.sc.out.push('E');
        match bound {
            Some((here, _)) => self.lifetime(slot_var(here, concorde_ty::binder::R_BOUND)),
            None => self.sc.out.push_str("L_"),
        }
    }

    /// `F [G <count - 1>] [U] [K <abi>] <inputs> [v] E <output>`.
    fn fn_sig(&mut self, list: u32, bound: Option<(&Bound, u32)>) {
        let l = self.take_list(list);
        let hdr = l[0];
        self.sc.out.push('F');
        if let Some((_, count)) = bound {
            self.binder(count);
        }
        if hdr & fnh::UNSAFE != 0 {
            self.sc.out.push('U');
        }
        let abi = ABI_NAMES.get((hdr >> fnh::ABI_SHIFT) as usize).copied().unwrap_or("Rust");
        match abi {
            "Rust" => {}
            "C" => self.sc.out.push_str("KC"),
            a => {
                self.sc.out.push('K');
                self.ident(0, &a.replace('-', "_"));
            }
        }
        let part = |m: &mut Self, i: usize, x: u32| match bound {
            Some((here, _)) => m.at_kid(here, i as u32, |m| m.ty(x)),
            None => m.ty(x),
        };
        let n = l.len() - 1;
        for (i, &x) in l[1..n].iter().enumerate() {
            part(self, i, x);
        }
        if hdr & fnh::VARIADIC != 0 {
            self.sc.out.push('v');
        }
        self.sc.out.push('E');
        part(self, n - 1, l[n]);
        self.give(l);
    }

    /// `<type> [n]<hex digits>_` of an integer, `bool` or `char` value; `p` for any other const.
    fn konst(&mut self, c: u32) {
        let l = self.take_list(c);
        if l.first() != Some(&ck::VALUE) || l.len() < 4 {
            self.give(l);
            self.sc.out.push('p');
            return;
        }
        let t = l[1];
        let v128 = if l.len() >= 6 {
            Some((l[2] as u128) | ((l[3] as u128) << 32) | ((l[4] as u128) << 64) | ((l[5] as u128) << 96))
        } else {
            None
        };
        let v = l[2] as u64 | (l[3] as u64) << 32;
        self.give(l);
        let k = self.cx.ent(t)[0];
        if !matches!(k, tk::INT | tk::UINT | tk::BOOL | tk::CHAR) {
            self.sc.out.push('p');
            return;
        }
        self.ty(t);
        if let Some(x) = v128 {
            if k == tk::INT && (x as i128) < 0 {
                self.sc.out.push('n');
                self.push_hex_u128((x as i128).unsigned_abs());
            } else {
                self.push_hex_u128(x);
            }
            return;
        }
        let mut v = v;
        if k == tk::INT {
            let bits = [8u32, 16, 32, 64, 128, 64].get(self.cx.ent(t)[1] as usize).copied().unwrap_or(64).min(64);
            let s = ((v << (64 - bits)) as i64) >> (64 - bits);
            if s < 0 {
                self.sc.out.push('n');
            }
            v = s.unsigned_abs();
        }
        self.push_hex_u128(v as u128);
    }
}

#[cfg(test)]
mod tests {
    use super::{SmallMap, build_crate_dis};
    use crate::inst::LibKrate;

    #[test]
    fn small_map_matches_fxmap_across_spill_and_clear() {
        let mut sm: SmallMap<u32, usize, 24> = SmallMap::default();
        // Below spill threshold: insert, overwrite, lookup.
        for i in 0..24u32 {
            sm.insert(i, i as usize * 10);
        }
        assert!(!sm.spilled);
        sm.insert(5, 999);
        assert!(!sm.spilled);
        assert_eq!(sm.get(&5), Some(&999));
        assert_eq!(sm.get(&23), Some(&230));
        assert_eq!(sm.get(&24), None);

        // Spill to FxMap on 25th unique key and verify all entries survive.
        for i in 24..64u32 {
            sm.insert(i, i as usize * 10);
        }
        assert!(sm.spilled);
        assert_eq!(sm.get(&5), Some(&999));
        for i in 0..64u32 {
            let expected = if i == 5 { 999 } else { i as usize * 10 };
            assert_eq!(sm.get(&i), Some(&expected));
        }
        sm.insert(40, 777);
        assert_eq!(sm.get(&40), Some(&777));

        // Clear resets back to fast inline mode and forgets spilled entries.
        sm.clear();
        assert!(!sm.spilled);
        assert_eq!(sm.get(&5), None);
        assert_eq!(sm.get(&40), None);
        sm.insert(40, 42);
        assert!(!sm.spilled);
        assert_eq!(sm.get(&40), Some(&42));
    }

    #[test]
    fn crate_dis_table_indexes_by_krate_id_in_o1() {
        let libs = [
            LibKrate {
                krate: 3,
                file: String::new(),
                root: std::path::PathBuf::new(),
                overflow_checks: true,
                disambiguator: 0xdead_beef,
                optimize: false,
            },
            LibKrate {
                krate: 12,
                file: String::new(),
                root: std::path::PathBuf::new(),
                overflow_checks: false,
                disambiguator: 0x1234_5678,
                optimize: false,
            },
        ];
        let tab = build_crate_dis(&libs, 5);
        assert_eq!(tab.len(), 13);
        assert_eq!(tab[0], 0);
        assert_eq!(tab[3], 0xdead_beef);
        assert_eq!(tab[12], 0x1234_5678);
    }
}
