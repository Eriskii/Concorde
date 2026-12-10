//! Owned, GPU-free tables the checker reads besides the solver's `World` (everything the front half computed that
//! body checking needs: paths, fields, variants, parameter indices, inherent impls, traits in scope).

use concorde_ty::print::Names;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::collections::HashMap;

#[derive(Default)]
pub struct Facts {
    /// Def path in the oracle's spelling (impl numbers joined by span).
    pub paths: Vec<String>,
    /// `struct`/`union`/`variant` -> field defs in order.
    pub fields: FxMap<u32, Vec<u32>>,
    /// `enum` -> variant defs.
    pub variants: FxMap<u32, Vec<u32>>,
    /// Per def: 0 unit, 1 tuple, 2 named (structs, variants).
    pub ctor: Vec<u8>,
    /// Associated fns that take `self`.
    pub has_self: Vec<bool>,
    /// Type and const parameter def -> index in its owner's full argument list.
    pub param_index: FxMap<u32, u32>,
    /// Type parameter def -> its default type (in the owner's parameter space).
    /// Owner -> its own type and const parameter defs in order.
    pub param_defs: FxMap<u32, Vec<u32>>,
    /// Owner -> indices (in the full argument list) of its const parameters.
    pub const_params: FxMap<u32, Vec<u32>>,
    pub param_default: FxMap<u32, u32>,
    /// Const parameter def -> its declared type.
    pub const_param_ty: FxMap<u32, u32>,
    /// Simplified self type -> inherent impl records (index into `World::impls`).
    pub inherent: FxMap<u32, Vec<u32>>,
    /// Trait method name -> `(trait, fn)` for fns that take `self`.
    pub methods_by_name: FxMap<u32, Vec<(u32, u32)>>,
    /// `(simplified self type, method name)` -> `(impl, fn)` for inherent methods that take `self`.
    pub inherent_methods: FxMap<(u32, u32), Vec<(u32, u32)>>,
    pub by_path: HashMap<String, Vec<u32>>,
    /// Module container -> traits in scope there (explicit items, glob imports, the crate's prelude).
    pub scope_traits: FxMap<u32, Vec<u32>>,
    /// Per def: the module container it lives in.
    pub module_of: Vec<u32>,
    /// Fns whose body declares items: the container of one of their anonymous `{block#k}` modules (its traits in
    /// scope are the union of all of them), and per `(fn, first token of a block)` the container of that block's
    /// module (the scope of the paths inside the block).
    pub body_scope: FxMap<u32, u32>,
    pub block_scope: FxMap<(u32, u32), u32>,
    /// Per def: crate index.
    pub krate: Vec<u32>,
    /// Symbol texts that are printed (type parameter names).
    pub syms: Vec<String>,
    pub gen_total: Vec<u32>,
    pub parents: Vec<u32>,
    pub names: Vec<u32>,
    /// Symbol of the name given to synthetic `impl Trait` parameters.
    pub impl_sym: u32,
}

impl Facts {
    /// The container in which the paths of `def`'s body are resolved.
    pub fn scope_of(&self, def: u32) -> u32 {
        self.body_scope.get(&def).copied().unwrap_or(self.module_of[def as usize])
    }

    pub fn def(&self, path: &str) -> Option<u32> {
        self.by_path.get(path).and_then(|v| v.first().copied())
    }
    pub fn lookup(&self, path: &str) -> u32 {
        self.def(path).unwrap_or(u32::MAX)
    }
}

impl Names for Facts {
    fn sym(&self, sym: u32) -> String {
        self.syms.get(sym as usize).cloned().unwrap_or_else(|| format!("sym{sym}"))
    }
    fn def_path(&self, def: u32) -> String {
        self.paths.get(def as usize).cloned().unwrap_or_else(|| format!("def{def}"))
    }
    fn def_name(&self, def: u32) -> String {
        let p = self.def_path(def);
        p.rsplit("::").next().unwrap_or("").to_string()
    }
    fn parent_def(&self, def: u32) -> u32 {
        self.parents.get(def as usize).copied().unwrap_or(u32::MAX)
    }
    fn generics_count(&self, def: u32) -> usize {
        self.gen_total.get(def as usize).copied().unwrap_or(0) as usize
    }
}
