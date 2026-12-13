//! Global lowering state: layouts, the instance table and worklist, rodata, vtables, lang items.

use crate::R;
use crate::inst::Key;
use crate::ty::TL;
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_check::typed::TypedBody;
use concorde_codegen::ir::{FuncId, ModuleBuf};
use concorde_layout::{HeaderCx, LayoutCx};
use concorde_resolve::consts::dk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashMap;
use std::rc::Rc;

pub struct Cx<'a> {
    pub f: &'a Facts,
    pub w: &'a World,
    pub sess: Session<'a>,
    pub prov: Provider<'a>,
    pub lc: LayoutCx<HeaderCx<'a>>,
    pub tls: FxMap<u32, Rc<TL>>,
    pub nd: FxMap<u32, bool>,
    pub fids: FxMap<Key, FuncId>,
    pub queue: Vec<Key>,
    pub strs: HashMap<Vec<u8>, u32>,
    pub vtables: FxMap<(u32, u32), u32>,
    pub statics: FxMap<u32, u32>,
    /// Statics in discovery order: `(def, data offset, type)`; their initializers run before `main`, but for those
    /// whose value is data.
    pub static_list: Vec<(u32, u32, u32)>,
    /// The statics whose room holds their value, evaluated at compile time (`Cx::static_value`); `None` in a scratch
    /// module, whose statics get their values from the const evaluator (`ceval.rs`), and with `CONCORDE_STATIC_DATA=0`.
    pub static_vals: Option<FxMap<u32, ()>>,
    pub user_krate: u32,
    /// Bytes `Fx::new` reserves for narrow slots (a retry of a function with too many slots; 0 normally).
    pub small_reserve: u32,
    /// The user's root file as named on the command line (for `Location`s).
    pub user_file: String,
    /// `-C panic=abort` (`Env::panic_abort`).
    pub panic_abort: bool,
    /// The `#[panic_handler]` fn (what `panic_impl` calls).
    pub panic_handler: Option<u32>,
    /// `#[track_caller]` per fn def, and the trait of each trait impl (for inherited `#[track_caller]`).
    pub tc: FxMap<u32, bool>,
    pub impl_trait: FxMap<u32, u32>,
    /// Externally implementable items of the user crate, once looked up (`eii.rs`).
    pub eii: Option<Box<crate::eii::Eii>>,
    /// `Location` constants: (file, line, column) -> data offset.
    pub locs: HashMap<(String, u32, u32), u32>,
    /// Line start offsets per file of the corpus.
    pub line_starts: FxMap<u32, Rc<Vec<u32>>>,
    /// Values of consts evaluated at compile time (`ceval.rs`), and types with their const lengths evaluated.
    pub const_vals: HashMap<(u32, u32, Vec<u32>), Rc<crate::ceval::CVal>>,
    /// Consts being evaluated (a cycle is an error, not a stack overflow).
    pub const_active: Vec<(u32, u32, Vec<u32>)>,
    pub evald: FxMap<(u32, u32), u32>,
    /// Types whose ADT shapes `fix_shapes` looked at.
    pub shapes_seen: std::collections::HashSet<u32>,
    pub bodies: usize,
    pub check_ms: f64,
    /// The `#[global_allocator]` static, once looked up.
    pub global_alloc: Option<Option<u32>>,
    /// Per fn def, whether it cannot unwind (`cannot_unwind`).
    pub nounwind: FxMap<u32, bool>,
    /// In a phase-B shard (`shards.rs`): the roots and this shard's index. A root is only declared where it is
    /// referenced (`ext_funcs`; it is lowered from the shared queue of root blocks, by whichever shard takes it), and
    /// the merge sends references to the copy that was lowered.
    pub owners: Option<(&'a RootIndex, u32)>,
    /// Functions declared for roots, in id order.
    pub ext_funcs: Vec<FuncId>,
    /// In a shard of the rounds (`shards.rs`): instances first referenced here, declared but not queued; the next round
    /// deals each to one shard.
    pub deferred: Option<Vec<(FuncId, Key)>>,
    /// The references each lowered function makes, logged for `refs::replay` (sharded lowering only).
    pub refs: Option<Box<crate::refs::Refs>>,
    /// Scratch modules and stacks for const evaluation, and which anonymous consts are generic (`ceval.rs`).
    pub ceval: crate::ceval::Scratch,
    /// The data items made in the module, in order (`merge_data.rs`), and the function being lowered (`u32::MAX`:
    /// none), which owns the promoted constants made meanwhile.
    pub items: Vec<crate::merge::Item>,
    pub cur_fn: u32,
    /// Phase A (unsharded): the statics each function addresses, `(function, static def)` in order, for the order of
    /// the static initializers (`refs::init_order`).
    pub static_refs: Vec<(u32, u32)>,
    /// Coroutine layouts (`coro.rs`): types scanned for coroutines, coroutines being measured, the body area the last
    /// lowered coroutine body measured.
    pub coro: crate::coro::CoroCx,
    /// What naming the instances looks up more than once (`mangle.rs`).
    pub mangle: crate::mangle::Cache,
}

/// The roots of sharded lowering by def (`(def, index in the roots)`, by def): whether a def is a root, and which.
pub struct RootIndex(Vec<(u32, u32)>);

impl RootIndex {
    /// The index of `roots` by def.
    pub fn of(roots: &[u32]) -> RootIndex {
        let mut v: Vec<(u32, u32)> = roots.iter().enumerate().map(|(i, &d)| (d, i as u32)).collect();
        if !v.is_sorted_by_key(|x| x.0) {
            v.sort_unstable_by_key(|x| x.0);
        }
        RootIndex(v)
    }

    /// The index of the root `def`, if it is one.
    pub fn get(&self, def: u32) -> Option<u32> {
        self.0.binary_search_by_key(&def, |x| x.0).ok().map(|i| self.0[i].1)
    }
}

impl<'a> Cx<'a> {
    /// The function id of instance `key`, declaring it and queueing it for lowering the first time (in a shard: unless
    /// it is a root, see `owners`).
    pub fn func_id(&mut self, m: &mut ModuleBuf, mut key: Key) -> FuncId {
        // A use of an implemented EII declaration is a use of its implementation.
        if key.kind == crate::inst::kind::ITEM
            && key.args.is_empty()
            && let Some(i) = self.eii_impl(key.def)
        {
            key.def = i;
        }
        if let Some(&f) = self.fids.get(&key) {
            self.log_func(f);
            return f;
        }
        let id = m.declare_func();
        let root = key.kind == crate::inst::kind::ITEM
            && key.args.is_empty()
            && self.owners.is_some_and(|(o, _)| o.get(key.def).is_some());
        self.fids.insert(key.clone(), id);
        match self.deferred.as_mut() {
            _ if root => self.ext_funcs.push(id),
            // Not a root: in a shard, it is claimed (`shards/claim.rs`; `owners` is set aside meanwhile during const
            // evaluation, which lowers what it runs itself).
            Some(d) if self.owners.is_some() => d.push((id, key)),
            _ => self.queue.push(key),
        }
        self.log_func(id);
        id
    }

    /// The checked body of fn `def` (checking it, and parsing it first, on demand).
    pub fn body_of(&mut self, def: u32) -> R<std::sync::Arc<TypedBody>> {
        if !self.sess.typed.contains_key(&def) {
            let t = std::time::Instant::now();
            let tcx = &mut self.lc.tcx.solver.tcx;
            self.sess.ensure(tcx, &mut self.prov, &[def])?;
            self.check_ms += t.elapsed().as_secs_f64() * 1e3;
            self.bodies += 1;
        }
        let tb = self.sess.typed.get(&def).cloned().ok_or_else(|| format!("no body for {}", self.path(def)))?;
        if let Some(u) = &tb.unsupported {
            return Err(format!("{}: checker: {u}", self.path(def)));
        }
        Ok(tb)
    }

    pub fn path(&self, def: u32) -> String {
        self.f.paths.get(def as usize).cloned().unwrap_or_else(|| format!("def{def}"))
    }

    pub fn name_of(&self, def: u32) -> String {
        let n = self.w.defs.get(def as usize).map_or(0, |d| d.name);
        self.f.syms.get(n as usize).cloned().unwrap_or_default()
    }

    pub fn is_foreign(&self, def: u32) -> bool {
        self.w.kind(self.w.parent(def)) == dk::FOREIGN_MOD
    }

    /// Is `def` a fn of an `extern "unadjusted"` block (an LLVM intrinsic core_arch declares)?
    pub fn is_unadjusted(&mut self, def: u32) -> bool {
        self.abi_name(def) == Some("unadjusted")
    }

    /// The edition of the crate that defines `def` (2024 when unknown).
    pub fn edition_of(&self, def: u32) -> u16 {
        let k = self.f.krate.get(def as usize).copied().unwrap_or(u32::MAX);
        self.prov.refs.corpus.specs.get(k as usize).map_or(2024, |s| s.edition as u16)
    }

    /// The edition of expander token `tok`'s span (rustc's `Span::edition`): the edition of the crate defining the
    /// macro whose expansion wrote it (its syntax context's latest mark), `None` for a token of the source (the root
    /// context: the body's crate) or one a macro copied from its arguments.
    pub fn edition_of_tok(&self, tok: u32) -> Option<u16> {
        let ex = self.prov.ex;
        let c = *ex.toks.ctx.get(tok as usize)?;
        if c == 0 {
            return None;
        }
        let e = ex.hyg.ctx.get(c as usize)?.expn;
        let m = ex.hyg.expn.get(e as usize)?.macro_id;
        let k = ex.macros.get(m as usize)?.crate_id;
        ex.crates.get(k as usize).map(|ci| ci.edition)
    }

    /// The ABI of fn `def`'s signature (`"Rust"`, `"C"`, ..).
    pub fn abi_name(&mut self, def: u32) -> Option<&'static str> {
        let sig = self.w.ty_of[def as usize];
        if sig == 0 || self.tkind(sig) != concorde_ty::consts::tk::FN_PTR {
            return None;
        }
        let hl = self.ent(sig)[1];
        let hdr = self.list(hl)[0];
        concorde_ty::consts::ABI_NAMES.get((hdr >> concorde_ty::consts::fnh::ABI_SHIFT) as usize).copied()
    }

    /// A fn that cannot unwind, as rustc's `fn_can_unwind` decides: an ABI without unwinding (`nounwind_abi`) or
    /// `#[rustc_nounwind]`. Cached.
    pub fn cannot_unwind(&mut self, def: u32) -> bool {
        if let Some(&x) = self.nounwind.get(&def) {
            return x;
        }
        let x = self.nounwind_abi(def) || self.item_attr(def, "rustc_nounwind");
        self.nounwind.insert(def, x);
        x
    }

    /// A fn whose ABI cannot unwind (`extern "C"` and the other foreign ABIs without `-unwind`): a panic that reaches
    /// its frame aborts (rustc's `UnwindAction::Terminate(Abi)` on every call of its body).
    pub fn nounwind_abi(&mut self, def: u32) -> bool {
        self.abi_name(def).is_some_and(|a| {
            !matches!(a, "Rust" | "rust-call" | "rust-cold" | "rust-intrinsic" | "C-unwind" | "system-unwind")
        })
    }

    /// Does the fn `def` carry the attribute `name` (looked up in the expander's arena)?
    pub fn has_attr(&self, def: u32, name: &str) -> bool {
        let node = self.w.defs[def as usize].node;
        let tl = self.prov.refs.corpus.parsed.ast.tok_lo.as_slice()[node as usize];
        let Some(&fnode) = self.prov.src.fn_by_tok.get(&tl) else { return false };
        let a = &self.prov.ex.arena;
        a.children(fnode as usize).any(|c| {
            a.kind(c) == concorde_syntax::ast::ATTR && self.f.syms.get(a.payload[c] as usize).is_some_and(|s| s == name)
        })
    }

    /// The `#[link_name = ".."]` of the fn `def` (a `cfg_attr` whose predicate holds counts), if any.
    pub fn link_name(&self, def: u32) -> Option<String> {
        let c = self.item_attr_node(def, "link_name")?;
        let ast = &self.prov.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = self.prov.ex;
        // Token by token: a macro's transcription (`concat!("..nxv", $elt, "i1")`) has tokens from several places.
        let mut text = String::new();
        for t in lo..hi {
            text.push_str(&String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)));
            text.push(' ');
        }
        // `link_name = concat!("llvm..nxv", 2, "i1")` (core_arch's SVE predicate conversions, made by a macro).
        if let Some(i) = text.find("concat") {
            let inner = text[i + 6..].trim_start().strip_prefix('!')?.trim_start().strip_prefix('(')?;
            let inner = &inner[..inner.find(')')?];
            return Some(inner.split(',').map(|p| p.trim().trim_matches('"')).collect());
        }
        let q0 = text.find('"')?;
        let q1 = q0 + 1 + text[q0 + 1..].find('"')?;
        Some(text[q0 + 1..q1].to_string())
    }

    /// The argument positions of `#[rustc_legacy_const_generics(i, ..)]` on the fn `def` (core_arch's intrinsics
    /// called as `vshrn_n_u16(x, 4)`: the argument at each position is the fn's next const generic argument).
    pub fn legacy_const_generics(&self, def: u32) -> Option<Vec<usize>> {
        let c = self.item_attr_node(def, "rustc_legacy_const_generics")?;
        let ast = &self.prov.refs.corpus.parsed.ast;
        let (lo, hi) = (ast.tok_lo.as_slice()[c] as usize, ast.tok_hi.as_slice()[c] as usize);
        let ex = self.prov.ex;
        let mut v = vec![];
        for t in lo..hi {
            let text = String::from_utf8_lossy(ex.src.text(*ex.toks.lo.get(t)?, *ex.toks.hi.get(t)?)).into_owned();
            if let Ok(i) = text.parse::<usize>() {
                v.push(i);
            }
        }
        (!v.is_empty()).then_some(v)
    }

    /// Does the item `def` carry the outer attribute `name` (in the header AST, before expansion)?
    pub fn item_attr(&self, def: u32, name: &str) -> bool {
        self.item_attr_node(def, name).is_some()
    }

    /// The `ATTR` node `name` of the item `def` in the spliced header AST, where `concorde-front` applied `cfg_attr`
    /// (a `cfg_attr` whose predicate holds is the attribute it stands for).
    fn item_attr_node(&self, def: u32, name: &str) -> Option<usize> {
        let ast = &self.prov.refs.corpus.parsed.ast;
        let node = self.w.defs[def as usize].node as usize;
        let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
        if node >= ast.n_nodes {
            return None;
        }
        let end = node + size[node] as usize;
        let mut c = node + 1;
        while c < end {
            if concorde_syntax::ast::kind_of(head[c]) == concorde_syntax::ast::ATTR
                && self.f.syms.get(payload[c] as usize).is_some_and(|s| s == name)
            {
                return Some(c);
            }
            c += size[c].max(1) as usize;
        }
        None
    }

    /// The `#[global_allocator]` static of the program, if any.
    pub fn global_allocator(&mut self) -> Option<u32> {
        if let Some(g) = self.global_alloc {
            return g;
        }
        let g = (0..self.w.defs.len() as u32)
            .find(|&d| self.w.kind(d) == dk::STATIC && self.item_attr(d, "global_allocator"));
        self.global_alloc = Some(g);
        g
    }

    /// Interns a byte string in rodata (not NUL-terminated), returning its offset. (An empty one takes a byte: every
    /// item has a place of its own, `merge_data.rs`.)
    pub fn rodata(&mut self, m: &mut ModuleBuf, bytes: &[u8]) -> u32 {
        if let Some(&o) = self.strs.get(bytes) {
            return o;
        }
        let o = m.add_rodata(if bytes.is_empty() { &[0] } else { bytes }, 1);
        self.log_item(o, bytes.len().max(1), 1, crate::merge::ik::RO, 0);
        self.strs.insert(bytes.to_vec(), o);
        o
    }

    /// Logs a data item just made (`items`).
    pub fn log_item(&mut self, off: u32, len: usize, align: usize, kind: u8, who: u32) {
        self.items.push(crate::merge::Item { off, len: len as u32, align: align as u32, kind, who });
    }
}
