//! Instances: keys and the environment of the lowerer (the worklist driver is `worklist`).

use concorde_check::facts::Facts;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World};

/// An instance to lower: what the function is (`kind`), its def (or type for drop glue) and generic arguments.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    pub kind: u8,
    pub def: u32,
    pub args: Vec<u32>,
    /// Instantiated by a crate whose `-C overflow-checks` is not the user crate's (a library's generic or
    /// `#[rustc_inherit_overflow_checks]` std code: `Cx::overflow_checks`, `Cx::inherit_ctx`). False in every build
    /// whose crates agree.
    pub inh: bool,
}

pub mod kind {
    /// A fn or assoc fn body.
    pub const ITEM: u8 = 0;
    /// A closure body (`def` = the closure's stand-in def, `args` = the closure type's arguments).
    pub const CLOSURE: u8 = 1;
    /// Drop glue (`def` = the type).
    pub const DROP: u8 = 2;
    /// A tuple struct / variant constructor used as a function value.
    pub const CTOR: u8 = 3;
    /// `FnOnce::call_once` of a fn pointer / fn item / closure by pointer (shims for vtables).
    pub const ONCE: u8 = 4;
    /// An anonymous const (`[x; size_of::<usize>()]`): `def` = the owner fn, `args` = `[node, owner's args..]`.
    pub const ANON_CONST: u8 = 5;
    /// A non-capturing closure coerced to a fn pointer (`def`, `args` as for `CLOSURE`): calls the closure body.
    pub const REIFY: u8 = 6;
    /// A coroutine's body (`def`, `args` as for `CLOSURE`): `(self, resume argument, mode)`, mode 0 resumes it, 1
    /// drops it (`coro.rs`).
    pub const CORO: u8 = 7;
    /// `Coroutine::resume`, `Future::poll`, `Iterator::next` of a coroutine (`def`, `args` as for `CLOSURE`): its body
    /// in mode 0.
    pub const CORO_SHIM: u8 = 8;
    /// A `#[track_caller]` fn (`def`, `args` as for `ITEM`) reached without a caller location (a fn pointer, the vtable
    /// slot of a method whose trait declaration does not track): calls it with the location of its definition, as
    /// rustc's `ReifyShim`.
    pub const TRACK: u8 = 9;
    /// The by-move future of an `async` closure (`coro::CL_MOVE`; `def`, `args` as for its body's `CORO`): its body
    /// (`coro.rs`, `lower_coro_move`), and its `Future::poll`.
    pub const CORO_MOVE: u8 = 10;
    pub const CORO_MOVE_SHIM: u8 = 11;
    /// The vtable slot of a method that takes `self` by value (`def`, `args` as for `ITEM`): rustc's `VTableShim`,
    /// which takes a pointer to the value (`closure.rs`, `lower_vtable_shim`).
    pub const VSHIM: u8 = 12;
    /// A trait method of a `dyn Trait` as a fn pointer (`<dyn Tr>::m as fn(_)`; `def`, `args` as for `ITEM`, `args[0]`
    /// the object type): rustc's `Virtual` instance reified, a function of the method's signature that calls the
    /// receiver's vtable slot (`closure.rs`, `lower_virtual_shim`).
    pub const VIRT: u8 = 13;
    /// Indirect-ABI bridge shim for an item (`def`, `args` as for `ITEM`) whose direct calls use selective
    /// non-escaping `ArgAbi::{W24, W32}`: accepts standard indirect (`ArgAbi::Ind`) parameters and forwards to `ITEM`.
    pub const ABI_SHIM: u8 = 14;
}

/// A library crate of the build compiled from source with the user crate (the user crate has an entry too, for its
/// `Location` paths).
#[derive(Clone, Debug)]
pub struct LibKrate {
    pub krate: u32,
    /// Its root file as `Location`s name it: as named on its command line (after `--remap-path-prefix`), and as loaded.
    pub file: String,
    pub root: std::path::PathBuf,
    /// Its `-C overflow-checks`.
    pub overflow_checks: bool,
    /// Its disambiguator in symbols (from its `-C metadata`; 0: none).
    pub disambiguator: u64,
    /// `-C opt-level` above 0: what LLVM's optimizations make observable is reproduced (a const argument's
    /// reference into a static stays the static's address, as LLVM merges the valtree's copy with it).
    pub optimize: bool,
}

impl Key {
    pub fn new(kind: u8, def: u32, args: Vec<u32>) -> Key {
        Key { kind, def, args, inh: false }
    }

    pub fn item(def: u32, args: Vec<u32>) -> Key {
        Key::new(kind::ITEM, def, args)
    }
}

/// Output crate kind driving entry-point and export rooting (`lower_all`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CrateKind {
    /// Executable binary (`fn main` / `_start` required; default).
    #[default]
    Bin,
    /// C-ABI dynamic library (`.dylib` / `.so`): compiles without `fn main`, rooting and exporting
    /// `#[no_mangle]`, `#[export_name]`, and `pub extern "C"`/`"C-unwind"`/`"system"` functions and
    /// `#[no_mangle]`/`#[export_name]` statics.
    Cdylib,
    /// C-ABI static archive (`.a`): same library-root export rooting as `Cdylib`.
    Staticlib,
}

impl CrateKind {
    #[inline]
    pub const fn is_lib(self) -> bool {
        matches!(self, Self::Cdylib | Self::Staticlib)
    }
}

pub struct Env<'a> {
    pub facts: &'a Facts,
    pub sworld: &'a World,
    pub dump: &'a Dump<'a>,
    pub tcx: Tcx,
    pub user_krate: u32,
    /// The user's root file as named on the command line.
    pub user_file: String,
    /// Target triple and ABI/object-format parameters (`TargetSpec::HOST` for default `aarch64-apple-darwin`).
    pub target: concorde_load::TargetSpec,
    /// Output crate kind (`Bin` by default; `Cdylib`/`Staticlib` compiles without `fn main` and roots C exports).
    pub crate_kind: CrateKind,
    /// `-C panic=abort`: a panic starts in `panic_abort` (which aborts) instead of `panic_unwind`.
    pub panic_abort: bool,
    /// `-C overflow-checks`: the arithmetic of the user crate's functions and closures and of std's
    /// `#[rustc_inherit_overflow_checks]` ones checks for overflow (`Cx::ovf`).
    pub overflow_checks: bool,
    /// The library crates compiled from source with the user crate (`--extern`, aux crates), which count as the user's
    /// (their failures fail the build, their `#[link]`s, exported fns and externally implementable items count).
    pub libs: std::sync::Arc<[LibKrate]>,
    /// For the modules of parallel phase-B shards (`Opts::shards`); without it phase B runs on this thread.
    pub ctx: Option<&'a concorde_gpu::MetalContext>,
    /// `AdtTable::build(dump, sworld)` done ahead (while the bodies are checked, say); `None` builds it here.
    pub adts: Option<concorde_layout::AdtTable>,
    /// A prior lowering of the same world (the macro host's, for a program in one world with it) whose module the
    /// module given to `lower_all` is: its functions are not lowered again (`prior.rs`).
    pub prior: Option<crate::prior::OnPrior>,
    /// What lowering allocates before it lowers anything, made ahead (`Ahead::make`).
    pub ahead: Option<crate::Ahead>,
}
