//! Owned, GPU-free tables the checker reads besides the solver's `World` (everything the front half computed that
//! body checking needs: paths, fields, variants, parameter indices, inherent impls, traits in scope).

use concorde_ty::dump::DefPaths;
use concorde_ty::print::Names;
use concorde_ty::solve_cpu::tcx::FxMap;

#[derive(Default)]
pub struct Facts {
    /// Def path in the oracle's spelling (impl numbers joined by span), made on first use; `paths.find` looks defs
    /// up by path (modules and defs without a node are not listed).
    pub paths: DefPaths,
    /// `struct`/`union`/`variant` -> field defs in order.
    pub fields: FxMap<u32, Vec<u32>>,
    /// `enum` -> variant defs.
    pub variants: FxMap<u32, Vec<u32>>,
    /// Explicit header enum discriminants: `Some(v)` when folded, `None` when deferred to const eval, absent if implicit.
    pub discriminants: FxMap<u32, Option<i128>>,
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
    /// Struct, enum, union or trait def -> the number of lifetime parameters it declares (only those with some).
    pub lifetimes: FxMap<u32, u8>,
    /// Const parameter def -> its declared type.
    pub const_param_ty: FxMap<u32, u32>,
    /// Simplified self type -> inherent impl records (index into `World::impls`).
    pub inherent: FxMap<u32, Vec<u32>>,
    /// Trait method name -> `(trait, fn)` for fns that take `self`.
    pub methods_by_name: FxMap<u32, Vec<(u32, u32)>>,
    /// `(simplified self type, method name)` -> `(impl, fn)` for inherent methods that take `self`.
    pub inherent_methods: FxMap<(u32, u32), Vec<(u32, u32)>>,
    /// Module container -> traits in scope there (explicit items, glob imports, the crate's prelude).
    pub scope_traits: FxMap<u32, Vec<u32>>,
    /// Per def: the module container it lives in.
    pub module_of: Vec<u32>,
    /// Field def, or associated fn / const of an inherent impl -> the module def its visibility is restricted to
    /// (private fields and methods, `pub(crate)`, `pub(in ..)`); public ones are absent.
    pub field_vis: FxMap<u32, u32>,
    /// Per def: crate index.
    pub krate: Vec<u32>,
    /// Symbol texts that are printed (type parameter names).
    pub syms: Vec<String>,
    /// The symbols of the lifetime names `static` and `_` (`'static`, `'_`; binder signatures).
    pub sym_static: u32,
    pub sym_anon: u32,
    pub gen_total: Vec<u32>,
    pub parents: Vec<u32>,
    pub names: Vec<u32>,
    /// Symbol of the name given to synthetic `impl Trait` parameters.
    pub impl_sym: u32,
    /// Traits in scope in a def beyond its module's (the checker adds those of the def and of its parents): traits
    /// declared inside each fn's body (for that body and the items nested in it), the trait of a trait impl (for its
    /// items), and the traits of the block `use`s around an item declared inside a block.
    pub body_traits: FxMap<u32, Vec<u32>>,
    /// The traits block `use`s (and glob `use`s of blocks) bring into scope in that block only: `(block, trait)` by the
    /// def whose body holds the block, the block an arena node (`Body::block_traits` once flattened).
    pub block_traits: FxMap<u32, Vec<(u32, u32)>>,
    /// Anonymous consts of fn signatures (`[u8; size_of::<Self>()]`): `(fn, ARRAY_LEN header node)`.
    pub sig_consts: Vec<(u32, u32)>,
    /// Inherent methods marked `#[unstable(feature = "..")]` -> the feature (`u32::widen`).
    pub unstable: FxMap<u32, String>,
    /// Fn -> the argument positions of `#[rustc_legacy_const_generics(..)]`: those arguments are its const generic
    /// arguments, in order (`prep/facts_build.rs`, `stability`).
    pub legacy_const: FxMap<u32, Vec<u32>>,
    /// Per crate: the features its root enables (`#![feature(..)]`, also inside `cfg_attr`).
    pub crate_features: Vec<Vec<String>>,
    /// Per crate: its edition (2015, 2018, 2021, 2024).
    pub crate_edition: Vec<u16>,
    /// Fn delegations (`reuse`), by the delegated fn's def (`prep/deleg.rs`).
    pub deleg: FxMap<u32, crate::prep::deleg::Deleg>,
    /// The identity arguments of the own generic parameters of a def that has no parameter defs (a delegated fn's
    /// are copies of its callee's): what `prep::synth::identity` gives them.
    pub own_idents: FxMap<u32, Vec<u32>>,
    /// Fn def -> opaque defs it is allowed to define via `#[define_opaque(..)]` (including secondary definers such as
    /// `restore_val<T>` taking `Erased<T>` as a parameter, and field-defining fns like `ObligationForest::new`).
    pub tait_definers: FxMap<u32, Vec<u32>>,
}

impl Facts {
    /// Returns the declared type of `owner`'s const parameter at written argument `index` (excluding lifetimes).
    pub(crate) fn const_arg_ty(&self, owner: u32, index: usize) -> Option<u32> {
        let param = self.param_defs.get(&owner)?.get(index)?;
        self.const_param_ty.get(param).copied()
    }

    /// Evaluates a unit enum variant cast (`Enum::Variant as <target>`) using recorded header discriminants,
    /// backtracking to the nearest preceding explicit discriminant; returns `None` for data-carrying enums or
    /// unevaluated predecessor initializers.
    pub(crate) fn variant_cast(&self, adt: u32, name: u32, target: &str) -> Option<u64> {
        let vars = self.variants.get(&adt)?;
        if vars.iter().any(|&v| self.ctor[v as usize] != 0 && self.fields.contains_key(&v)) {
            return None;
        }
        let i = vars.iter().position(|&v| self.names[v as usize] == name)?;
        if self.ctor[vars[i] as usize] != 0 {
            return None;
        }
        let mut value = i as i128;
        for (offset, v) in vars[..=i].iter().rev().enumerate() {
            if let Some(&base) = self.discriminants.get(v) {
                value = base?.checked_add(offset as i128)?;
                break;
            }
        }
        let n = concorde_ty::const_expr::cast_int(value, target)?;
        u64::try_from(n).ok().or_else(|| i64::try_from(n).ok().map(|n| n as u64))
    }

    pub fn def(&self, path: &str) -> Option<u32> {
        self.paths.find(path).next()
    }
    pub fn lookup(&self, path: &str) -> u32 {
        self.def(path).unwrap_or(u32::MAX)
    }
    /// Batch-resolves `paths` in one pass via [`DefPaths::find_first_many`] (never triggers the ~6 MB full index).
    pub fn defs_many(&self, paths: &[&str]) -> Vec<Option<u32>> {
        self.paths.find_first_many(paths)
    }
    /// Like [`Self::defs_many`], mapping missing entries to `u32::MAX`.
    pub fn lookups_many(&self, paths: &[&str]) -> Vec<u32> {
        self.paths.find_first_many(paths).into_iter().map(|x| x.unwrap_or(u32::MAX)).collect()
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
    fn lifetimes(&self, def: u32) -> usize {
        self.lifetimes.get(&def).copied().unwrap_or(0) as usize
    }
}
