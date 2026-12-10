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
    /// Statics in discovery order: `(def, data offset, type)`; their initializers run before `main`.
    pub static_list: Vec<(u32, u32, u32)>,
    pub user_krate: u32,
    /// Bytes `Fx::new` reserves for narrow slots (a retry of a function with too many slots; 0 normally).
    pub small_reserve: u32,
    /// The user's root file as named on the command line (for `Location`s).
    pub user_file: String,
    /// The `#[panic_handler]` fn (what `panic_impl` calls).
    pub panic_handler: Option<u32>,
    /// `#[track_caller]` per fn def, and the trait of each trait impl (for inherited `#[track_caller]`).
    pub tc: FxMap<u32, bool>,
    pub impl_trait: FxMap<u32, u32>,
    /// `Location` constants: (file, line, column) -> data offset.
    pub locs: HashMap<(String, u32, u32), u32>,
    /// Line start offsets per file of the corpus.
    pub line_starts: FxMap<u32, Rc<Vec<u32>>>,
    /// Values of consts evaluated at compile time (`ceval.rs`), and types with their const lengths evaluated.
    pub const_vals: HashMap<(u32, u32, Vec<u32>), Rc<Vec<u8>>>,
    /// Consts being evaluated (a cycle is an error, not a stack overflow).
    pub const_active: Vec<(u32, u32, Vec<u32>)>,
    pub evald: FxMap<(u32, u32), u32>,
    /// Types whose ADT shapes `fix_shapes` looked at.
    pub shapes_seen: std::collections::HashSet<u32>,
    pub bodies: usize,
    pub check_ms: f64,
    /// In a phase-B shard (`shards.rs`): the shard of every root (def -> shard index) and this shard's index. Another
    /// shard's root is declared here but not lowered (`ext_funcs`); the merge sends its references to the owner's copy.
    pub owners: Option<(&'a FxMap<u32, u32>, u32)>,
    /// Functions declared for roots another shard owns, in id order.
    pub ext_funcs: Vec<FuncId>,
    /// Scratch modules and stacks for const evaluation, and which anonymous consts are generic (`ceval.rs`).
    pub ceval: crate::ceval::Scratch,
}

impl<'a> Cx<'a> {
    /// The function id of instance `key`, declaring it and queueing it for lowering the first time (unless it is a
    /// root another shard owns: see `owners`).
    pub fn func_id(&mut self, m: &mut ModuleBuf, key: Key) -> FuncId {
        if let Some(&f) = self.fids.get(&key) {
            return f;
        }
        let id = m.declare_func();
        let ext = key.kind == crate::inst::kind::ITEM
            && key.args.is_empty()
            && self.owners.is_some_and(|(o, me)| o.get(&key.def).is_some_and(|&s| s != me));
        self.fids.insert(key.clone(), id);
        if ext {
            self.ext_funcs.push(id);
        } else {
            self.queue.push(key);
        }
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

    /// Interns a byte string in rodata (not NUL-terminated), returning its offset.
    pub fn rodata(&mut self, m: &mut ModuleBuf, bytes: &[u8]) -> u32 {
        if let Some(&o) = self.strs.get(bytes) {
            return o;
        }
        let o = m.add_rodata(bytes, 1);
        self.strs.insert(bytes.to_vec(), o);
        o
    }
}
