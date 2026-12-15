//! Symbol names: rustc's v0 mangling (`_R..`), the default of rustc 1.99 on this target, so that std's symbolizer
//! names the frames of our executables' backtraces as it names those of rustc's builds (`docs/LOWER.md`, "Symbols").
//!
//! An instance's symbol spells its def path (crate root, modules, items, impls as `<T>` / `<T as Trait>`, a trait's own
//! items as `<T as Trait>::f`, closure-like expressions as `{closure#N}`, shims as `{shim:reify#0}`) with its generic
//! arguments (trailing ones equal to their defaults left out), and backreferences for the paths and types it repeats,
//! as `rustc_symbol_mangling::v0` does. What std prints of it in a short backtrace (`{:#}`: no crate hashes) is what it
//! prints for rustc's symbol. What differs, and shows only in full backtraces or `nm`: impls carry no disambiguators,
//! nor do the std graph's crate roots (a library's or the program's root has its `-C metadata`'s, so two crates of one
//! name never share a symbol), the instantiating crate is left out, and late-bound regions are erased (`for<'a> fn(&'a u8)` is
//! `fn(&u8)`, as everywhere in the checker).

use crate::cx::Cx;
use crate::inst::{Key, kind};
use concorde_check::facts::Facts;
use concorde_check::session::Provider;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::{ABI_NAMES, CONST_TAG, NONE, ck, fnh, tk, ty};
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::{FxMap, Tcx, dyn_parts};
use std::fmt::Write;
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
    /// The mangler's tables, kept between symbols for their memory.
    scratch: Scratch,
}

#[derive(Default)]
struct Scratch {
    out: String,
    paths: FxMap<(u32, u32, u64), usize>,
    types: FxMap<u32, usize>,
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
    pub fn_once: u32,
    pub panic_handler: Option<u32>,
    pub user_krate: u32,
    /// The user crate and the libraries compiled with it (`Env::libs`): their disambiguators.
    pub libs: &'c [crate::inst::LibKrate],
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
        let (closures, typed, lazy) = (self.sess.closures.clone(), self.sess.typed.clone(), self.sess.lazy.clone());
        let libs = self.libs.clone();
        let mut s = SymCx {
            tcx: &mut self.lc.tcx.solver.tcx,
            mangle: &mut self.mangle,
            f: self.f,
            w: self.w,
            prov: self.prov,
            closures: &closures,
            typed: &typed,
            lazy: lazy.as_deref(),
            fn_once: self.sess.lang.fn_once,
            panic_handler: self.panic_handler,
            user_krate: self.user_krate,
            libs: &libs,
        };
        f(&mut s)
    }
}

impl<'a> SymCx<'_, 'a> {
    /// The typed body of `def` (`Session::body`).
    fn body(&self, def: u32) -> Option<Arc<TypedBody>> {
        match self.typed.get(&def) {
            Some(tb) => Some(tb.clone()),
            None => self.lazy?.get(def),
        }
    }

    /// The symbol of instance `key` as the symbol table spells it (with the Mach-O underscore).
    pub fn symbol(&mut self, key: &Key) -> Box<str> {
        if key.kind == kind::ITEM
            && !key.inh
            && let Some(s) = self.fixed_symbol(key.def)
        {
            return s;
        }
        if key.kind == kind::ITEM && !key.inh && self.is_rust_try(key) {
            return "___rust_try".into();
        }
        let mut m = Mangler::new(self);
        m.instance(key);
        if m.over {
            // A symbol past the bounds: its def path alone.
            m.reset();
            m.instance(&Key { args: vec![], ..key.clone() });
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
                let d = match self.closures.get(&e[1]) {
                    Some(&(owner, _)) => owner,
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
        if let Some(s) = self.mangle.fixed.get(&def) {
            return s.clone();
        }
        let s = if (def as usize) < self.w.defs.len() { self.fixed_symbol_uncached(def) } else { None };
        self.mangle.fixed.insert(def, s.clone());
        s
    }

    fn fixed_symbol_uncached(&mut self, def: u32) -> Option<Box<str>> {
        let internal = |name: &str| format!("__RNvC7___rustc{}", ident_text(name)).into_boxed_str();
        if self.panic_handler == Some(def) {
            return Some(internal("rust_begin_unwind"));
        }
        if !matches!(self.w.kind(def), dk::FN | dk::ASSOC_FN | dk::STATIC) {
            return None;
        }
        let name = self.def_name(def);
        if name == "rust_eh_personality" {
            return Some(format!("_{name}").into_boxed_str());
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
                        if t.contains("no_mangle") {
                            no_mangle = true;
                        } else if t.contains("export_name")
                            && let Some(q0) = t.find('"')
                            && let Some(q1) = t[q0 + 1..].find('"')
                        {
                            export = Some(t[q0 + 1..q0 + 1 + q1].to_string());
                        }
                    }
                    _ => {}
                }
            }
            c += size[c].max(1) as usize;
        }
        if let Some(x) = export {
            Some(format!("_{x}").into_boxed_str())
        } else if no_mangle {
            Some(format!("_{name}").into_boxed_str())
        } else if internal_sym {
            Some(internal(name))
        } else {
            None
        }
    }

    /// The closure-like expressions around closure-like node `node` of `owner`'s body and itself, outermost first, as
    /// their indices among their siblings (`{closure#N}` per level).
    fn closure_chain(&mut self, owner: u32, node: u32) -> Vec<u32> {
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
        let mut chain = vec![];
        let mut n = node;
        while let Some(&(p, i)) = ix.get(&n) {
            chain.push(i);
            if p == NONE || chain.len() > 64 {
                break;
            }
            n = p;
        }
        chain.reverse();
        chain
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
        self.sc.out.push_str("__R");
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
            // A constructor: rustc's `DefPathData::Ctor` under the struct or variant (printed as the struct or variant).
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
            // A closure as a fn pointer: rustc's `ClosureOnceShim`, `<{closure} as FnOnce<(A,)>>::call_once`.
            kind::REIFY => self.reify(key),
            // A `#[track_caller]` fn as a fn pointer or vtable slot, or a `dyn Tr` method as a fn pointer: rustc's
            // `ReifyShim`, `f::{shim:reify#0}`.
            kind::TRACK | kind::VIRT => {
                self.sc.out.push_str("NS");
                self.path(key.def, &key.args);
                self.ident(0, "reify");
            }
            // A by-value `self` method's vtable slot: rustc's `VTableShim`, `<T as Tr>::f::{shim:vtable#0}`.
            kind::VSHIM => {
                self.sc.out.push_str("NS");
                self.path(key.def, &key.args);
                self.ident(0, "vtable");
            }
            // A vtable's `call_once` of a fn item or closure: rustc's `VTableShim` around the shim,
            // `<F as FnOnce<A>>::call_once::{shim:vtable#0}`. `call` and `call_mut` are the shims themselves, and so is
            // any of a fn pointer (rustc's `FnPtrShim`, which calls through generic `F: Fn*` code also use).
            kind::ONCE
                if self.cx.def_name(key.def) == "call_once"
                    && key.args.first().is_some_and(|&t| self.cx.ent(t)[0] != tk::FN_PTR) =>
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
        let &(owner, node) = self.cx.closures.get(&def)?;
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

    /// `[s<dis - 1>]<identifier>`.
    fn ident(&mut self, dis: u64, name: &str) {
        if dis > 0 {
            self.sc.out.push('s');
            self.push_int62(dis - 1);
        }
        let name = name.strip_prefix("r#").unwrap_or(name);
        let _ = write!(self.sc.out, "{}", name.len());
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
            let dis = self.cx.libs.iter().find(|l| l.krate == k).map_or(0, |l| l.disambiguator);
            self.ident(dis, name);
            return;
        }
        if k == dk::IMPL {
            return self.impl_path(def, args);
        }
        // The parent's arguments come first; a trait's `Self` is not printed among its own.
        let np = match k {
            dk::VARIANT => args.len(),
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
            dk::FN | dk::ASSOC_FN | dk::CONST | dk::ASSOC_CONST | dk::STATIC => 'v',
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
            let tl = self.cx.tcx.list(rec.tref).to_vec();
            let ta = self.cx.tcx.subst_all(&tl, iargs);
            self.path(rec.trait_def, &ta);
        }
    }

    /// `N C <parent> [dis] 0` per closure-like level: the owner's path, then `{closure#N}` for each.
    fn closure_path(&mut self, def: u32, args: &[u32]) {
        let Some(&(owner, node)) = self.cx.closures.get(&def) else {
            self.sc.out.push_str("C7closure");
            return;
        };
        let chain = self.cx.closure_chain(owner, node);
        if chain.is_empty() {
            self.sc.out.push_str("NC");
            self.path(owner, args);
            self.ident(0, "");
            return;
        }
        for _ in &chain {
            self.sc.out.push_str("NC");
        }
        self.path(owner, args);
        for &i in &chain {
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

    fn ty(&mut self, t: u32) {
        let e = self.cx.ent(t);
        let k = e[0];
        // The bound regions below `t`: the caller's, and those of its own binder (`binder.rs`), which `F` / `D` open.
        let mut here = std::mem::take(&mut self.act);
        let outer = self.nbound;
        let mut count = 0;
        if matches!(k, tk::FN_PTR | tk::DYN) && e[2] != 0 {
            let words = self.cx.tcx.list(e[2]).to_vec();
            for (v, st) in concorde_ty::binder::entries(&words) {
                here.push((outer + v, st.to_vec()));
                count = count.max(v + 1);
            }
        }
        if !here.is_empty() {
            // Not shared with a backreference: the same type elsewhere may bind other regions.
            self.ty_bound(t, e, here, count);
            self.nbound = outer;
            return;
        }
        let basic = match k {
            tk::BOOL => "b",
            tk::CHAR => "c",
            tk::STR => "e",
            tk::NEVER => "z",
            tk::INT => ["a", "s", "l", "x", "n", "i"].get(e[1] as usize).copied().unwrap_or("p"),
            tk::UINT => ["h", "t", "m", "y", "o", "j"].get(e[1] as usize).copied().unwrap_or("p"),
            tk::FLOAT => ["C3f16", "f", "d", "C4f128"].get(e[1] as usize).copied().unwrap_or("p"),
            tk::TUPLE if self.cx.tcx.list(e[1]).is_empty() => "u",
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT | tk::ARRAY | tk::SLICE | tk::TUPLE => "",
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::FOREIGN | tk::FN_PTR | tk::DYN => "",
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
                self.ty(e[1]);
            }
            tk::ARRAY => {
                self.sc.out.push('A');
                self.ty(e[1]);
                self.konst(e[2]);
            }
            tk::SLICE => {
                self.sc.out.push('S');
                self.ty(e[1]);
            }
            tk::TUPLE => {
                self.sc.out.push('T');
                let l = self.take_list(e[1]);
                for &x in &l {
                    self.ty(x);
                }
                self.give(l);
                self.sc.out.push('E');
            }
            tk::ADT | tk::FN_DEF => {
                let a = self.take_list(e[2]);
                self.path(e[1], &a);
                self.give(a);
            }
            tk::CLOSURE => {
                let a = self.take_list(e[2]);
                self.closure_path(e[1], &a[..a.len().saturating_sub(3)]);
                self.give(a);
            }
            tk::FOREIGN => self.path(e[1], &[]),
            tk::FN_PTR => self.fn_sig(e[1], None),
            _ => self.dyn_ty(e[1]),
        }
        self.depth -= 1;
        self.sc.types.insert(t, at);
    }

    /// `ty` of a type with bound regions below it (`here`; `count` of them its own binder's): written out, without
    /// backreferences.
    fn ty_bound(&mut self, t: u32, e: [u32; 4], here: Vec<(u32, Vec<u32>)>, count: u32) {
        if self.bounded() {
            self.sc.out.push('p');
            return;
        }
        self.depth += 1;
        let k = e[0];
        match k {
            tk::REF | tk::REF_MUT | tk::PTR_CONST | tk::PTR_MUT => {
                self.sc.out.push(match k {
                    tk::REF => 'R',
                    tk::REF_MUT => 'Q',
                    tk::PTR_CONST => 'P',
                    _ => 'O',
                });
                if matches!(k, tk::REF | tk::REF_MUT)
                    && let Some(v) = slot_var(&here, concorde_ty::binder::R)
                {
                    self.lifetime(Some(v));
                }
                self.at_kid(&here, 0, |m| m.ty(e[1]));
            }
            tk::ARRAY => {
                self.sc.out.push('A');
                self.at_kid(&here, 0, |m| m.ty(e[1]));
                self.konst(e[2]);
            }
            tk::SLICE => {
                self.sc.out.push('S');
                self.at_kid(&here, 0, |m| m.ty(e[1]));
            }
            tk::TUPLE => {
                self.sc.out.push('T');
                let l = self.take_list(e[1]);
                for (i, &x) in l.iter().enumerate() {
                    self.at_kid(&here, i as u32, |m| m.ty(x));
                }
                self.give(l);
                self.sc.out.push('E');
            }
            tk::ADT | tk::FN_DEF => {
                let a = self.take_list(e[2]);
                self.pact = here;
                self.path_uncached(e[1], &a);
                self.pact.clear();
                self.give(a);
            }
            tk::FN_PTR => {
                self.nbound += count;
                self.fn_sig(e[1], Some((&here, count)));
            }
            tk::DYN => {
                self.nbound += count;
                self.dyn_ty_bound(e[1], &here, count);
            }
            _ => {
                // No region slot of these kinds is recorded: written as usual.
                self.depth -= 1;
                let _ = t;
                return self.ty_plain(e);
            }
        }
        self.depth -= 1;
    }

    /// `ty`'s writing of a type with nothing bound below it, without the backreference (`ty_bound`'s other kinds).
    fn ty_plain(&mut self, e: [u32; 4]) {
        match e[0] {
            tk::CLOSURE => {
                let a = self.take_list(e[2]);
                self.closure_path(e[1], &a[..a.len().saturating_sub(3)]);
                self.give(a);
            }
            tk::FOREIGN => self.path(e[1], &[]),
            _ => self.sc.out.push('p'),
        }
    }

    /// `dyn_ty` with a binder and bound regions: `D G<count - 1> <principal> .. E <region bound>`.
    fn dyn_ty_bound(&mut self, list: u32, here: &Bound, count: u32) {
        let l = self.take_list(list);
        let p = dyn_parts(&l);
        self.sc.out.push('D');
        self.binder(count);
        if p.principal != NONE && p.principal != 0 {
            // The principal's arguments are the object's kids `0..`, its bindings' terms the kids after them.
            let nargs = p.args.len() as u32;
            let mut pargs = vec![ty::ERROR];
            pargs.extend_from_slice(&l[p.args.clone()]);
            // Kid i < nargs of the object is argument i + 1 of the principal's path (after `Self`); its lifetime slots
            // are the path's; the binding terms (kids from nargs) and the region bound are written below.
            let r = concorde_ty::binder::R;
            let shifted: Vec<(u32, Vec<u32>)> = here
                .iter()
                .filter_map(|(v, st)| match st[0] {
                    s0 if s0 & r == 0 && s0 < nargs => {
                        let mut st = st.clone();
                        st[0] += 1;
                        Some((*v, st))
                    }
                    s0 if s0 & r != 0 && s0 != concorde_ty::binder::R_BOUND && st.len() == 1 => Some((*v, st.clone())),
                    _ => None,
                })
                .collect();
            self.pact = shifted;
            self.path_uncached(p.principal, &pargs);
            self.pact.clear();
            for (j, b) in l[p.binds.clone()].chunks(2).enumerate() {
                self.sc.out.push('p');
                let name = self.cx.def_name(b[0]);
                self.ident(0, name);
                let term = b[1];
                self.at_kid(here, nargs + j as u32, |m| m.arg(term));
            }
        }
        let mut autos: Vec<(usize, u32)> = l[p.autos.clone()]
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
        self.give(l);
        self.sc.out.push('E');
        let rb = slot_var(here, concorde_ty::binder::R_BOUND);
        self.lifetime(rb);
    }

    /// `F [G <count - 1>] [U] [K <abi>] <inputs> [v] E <output>`; `bound`: the bound regions of the signature's binder
    /// (`here`, which `at_kid` hands each part) and their count.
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

    /// `D <principal [bindings]> <autos> E L_`.
    fn dyn_ty(&mut self, list: u32) {
        let l = self.take_list(list);
        let p = dyn_parts(&l);
        self.sc.out.push('D');
        if p.principal != NONE && p.principal != 0 {
            let mut pargs = vec![ty::ERROR];
            pargs.extend_from_slice(&l[p.args.clone()]);
            self.path(p.principal, &pargs);
            for b in l[p.binds.clone()].chunks(2) {
                self.sc.out.push('p');
                let name = self.cx.def_name(b[0]);
                self.ident(0, name);
                self.arg(b[1]);
            }
        }
        let mut autos: Vec<(usize, u32)> = l[p.autos.clone()]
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
        self.give(l);
        self.sc.out.push_str("EL_");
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
                let _ = write!(self.sc.out, "{:x}_", (x as i128).unsigned_abs());
            } else {
                let _ = write!(self.sc.out, "{x:x}_");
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
        let _ = write!(self.sc.out, "{v:x}_");
    }
}
