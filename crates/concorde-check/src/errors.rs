//! Type errors of a body: what makes rustc reject the program, or what this checker cannot type (a gap of its own).
//! Either way the body is not clean: its types are not ones rustc would have given it, and a program built from them
//! may run wrongly. Every place the checker gives up on a node records one (`Chk::type_err`, and the failed
//! unifications of `Infer::fails`), with the node it was checking; the results carry them printed (`TypedBody::errors`)
//! and the driver fails the build when one is in the user crate (docs/TYPES.md, rules 240-259).

use crate::ast::k;
use crate::cx::{Chk, cf, pk};
use crate::infer::ORG_BODY;
use concorde_ty::consts::{CONST_TAG, UNSET};
use concorde_ty::print::Printer;
use concorde_ty::solve_cpu::Status;

/// Error kinds.
pub mod ek {
    /// Two types that must be equal are not (a unification failed).
    pub const MISMATCH: u8 = 1;
    /// A call with the wrong number of arguments.
    pub const ARGS: u8 = 2;
    /// `T: Trait` does not hold.
    pub const OBLIG: u8 = 3;
    /// A projection that cannot be normalized.
    pub const PROJ: u8 = 4;
    /// A callee that is not callable with these arguments.
    pub const CALL: u8 = 5;
    /// A dereference of a type that has none.
    pub const DEREF: u8 = 6;
    /// A pattern that does not fit the matched type.
    pub const PAT: u8 = 7;
    /// An item still undecided after the last phase (rustc: "type annotations needed").
    pub const STUCK: u8 = 8;
    /// The checker gave up on the body (`BodyInfo::unsupported`).
    pub const UNSUPPORTED: u8 = 9;
    /// A node has the error type.
    pub const ERROR_TYPE: u8 = 10;
    /// A node still has an inference variable.
    pub const INFER_LEFT: u8 = 11;
    /// The solver cannot answer `T: Trait` (overflow, an unsupported type, a builtin it lacks).
    pub const SOLVER: u8 = 12;
    /// Method or associated item not found on a type (rustc: E0599).
    pub const NO_METHOD: u8 = 13;
    /// Path / value not found in scope (rustc: E0425).
    pub const UNRESOLVED: u8 = 14;
    /// Field not found on a type (rustc: E0609).
    pub const NO_FIELD: u8 = 15;
    /// Struct literal names a field that does not exist (rustc: E0560).
    pub const NO_STRUCT_FIELD: u8 = 16;
    /// Closure capture usage violates required `Fn`/`FnMut` bound (rustc: E0525).
    pub const CLOSURE_KIND: u8 = 17;
    /// Wrong number of explicit generic arguments on an associated type (rustc: E0107).
    pub const GAT_ARITY: u8 = 18;
    /// Generic argument kind mismatch (type vs const, rustc: E0747).
    pub const GENERIC_KIND: u8 = 19;
    /// Rust 2024 match ergonomics (RFC 3627): explicit `ref`/`mut`/`&` within an implicitly-borrowing pattern.
    pub const PAT_BIND_MODE: u8 = 20;
    /// Bit on a kind: an error of a group whose strict check is off by default (`Chk::lenient`, rules 253-254 and
    /// 500-519): listed by `CONCORDE_TYPE_ERRORS` (and only recorded then), never failing a build or making a body
    /// unclean; `CONCORDE_STRICT_ALL=1` makes them errors.
    pub const LENIENT: u8 = 0x80;
    pub const N: usize = 21;
    pub const NAMES: [&str; N] = [
        "?",
        "mismatched types",
        "argument count",
        "unsatisfied bound",
        "projection",
        "not callable",
        "no deref",
        "pattern",
        "undecided",
        "unsupported",
        "error type",
        "inference variable left",
        "solver gave up",
        "no method",
        "unresolved path",
        "no field",
        "unknown struct field",
        "closure kind mismatch",
        "associated type argument count",
        "generic argument kind",
        "binding mode",
    ];

    /// Rustc diagnostic error code for an `ek::*` kind (`None` for internal/unsupported kinds).
    pub fn code(kind: u8) -> Option<&'static str> {
        match kind & !LENIENT {
            MISMATCH | PAT => Some("E0308"),
            ARGS => Some("E0061"),
            OBLIG => Some("E0277"),
            CALL => Some("E0618"),
            DEREF => Some("E0614"),
            STUCK | INFER_LEFT => Some("E0282"),
            NO_METHOD => Some("E0599"),
            UNRESOLVED => Some("E0425"),
            NO_FIELD => Some("E0609"),
            NO_STRUCT_FIELD => Some("E0560"),
            CLOSURE_KIND => Some("E0525"),
            GAT_ARITY => Some("E0107"),
            GENERIC_KIND => Some("E0747"),
            _ => None,
        }
    }
}

/// Human-readable description of an AST node kind for user-facing type errors (never leaks raw `E_*`/`PAT_*` names).
pub(crate) fn human_node_kind(kd: u16) -> &'static str {
    match kd {
        k::E_CALL | k::E_METHOD => "call",
        k::E_TRY => "`?` expression",
        k::E_PATH => "path",
        k::E_FIELD | k::E_TUPLE_FIELD => "field access",
        k::E_INDEX => "index expression",
        k::E_CLOSURE => "closure",
        k::E_BLOCK => "block",
        k::E_IF => "`if` expression",
        k::E_MATCH => "`match` expression",
        k::E_STRUCT => "struct literal",
        k::E_TUPLE => "tuple",
        k::E_ARRAY | k::E_REPEAT => "array",
        k::E_REF => "borrow expression",
        k::E_CAST => "cast expression",
        k::E_RETURN => "`return` expression",
        k::E_BREAK => "`break` expression",
        k::E_AWAIT => "`.await` expression",
        k::E_FORMAT_ARGS => "format argument",
        k::PAT_IDENT => "binding",
        x if (k::PAT_WILD..=k::PAT_CONST).contains(&x) => "pattern",
        _ => "expression",
    }
}

/// A type error as the checker found it: the body (index in the wave), the node (global, `UNSET` if none) and up to
/// two operands whose meaning depends on the kind (types, a trait def and an argument list, a pending kind).
#[derive(Clone, Copy, Debug)]
pub struct RawErr {
    pub body: u32,
    pub kind: u8,
    pub node: u32,
    pub a: u32,
    pub b: u32,
}

/// A type error of a typed body: the kind, the node (local to the body, `UNSET` if none) and the message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeErr {
    pub kind: u8,
    pub node: u32,
    pub msg: String,
}

/// Errors kept per body (the first ones; a body with one is not clean, more add nothing to the verdict).
pub const MAX_PER_BODY: usize = 8;

impl Chk<'_> {
    #[inline]
    pub(crate) fn crate_flag(&self, bi: usize, flag: u8) -> Option<bool> {
        if self.lang.crate_flags.is_empty() {
            return None;
        }
        let kr = self.f.krate.get(self.bi[bi].def as usize).copied().unwrap_or(u32::MAX);
        Some(self.lang.crate_flags.get(kr as usize).copied().unwrap_or(0) & flag != 0)
    }

    #[inline]
    pub(crate) fn has_feature(&self, bi: usize, flag: u8, name: &str) -> bool {
        self.crate_flag(bi, flag).unwrap_or_else(|| self.crate_feature(bi, name))
    }

    fn origin_loc(&self, o: u32) -> Option<(usize, u32)> {
        let (bi, node) = match o {
            UNSET => return None,
            o if o & ORG_BODY != 0 => ((o & !ORG_BODY) as usize, UNSET),
            g => (self.body_of(g), g),
        };
        (bi < self.bi.len()).then_some((bi, node))
    }

    /// Records a type error of body `bi` at global node `node` (`UNSET`: the body's); one of a lenient group as such.
    pub fn type_err(&mut self, bi: usize, kind: u8, node: u32, a: u32, b: u32) {
        // Specialization projection gap (rule 518).
        let spec = kind == ek::PROJ && !strict_all() && self.has_feature(bi, cf::SPECIALIZATION, "specialization");
        let off = spec
            || (node != UNSET && self.body_of(node) == bi && self.lenient(bi, node))
            || (kind == ek::MISMATCH && self.alias_gap(bi, a, b));
        self.push_err(bi, if off { kind | ek::LENIENT } else { kind }, node, a, b);
    }

    /// Records an error of a group that is off by default (`ek::LENIENT`), an error with `CONCORDE_STRICT_ALL=1`.
    pub fn type_err_off(&mut self, bi: usize, kind: u8, node: u32, a: u32, b: u32) {
        self.push_err(bi, if strict_all() { kind } else { kind | ek::LENIENT }, node, a, b);
    }

    fn push_err(&mut self, bi: usize, kind: u8, node: u32, a: u32, b: u32) {
        let lenient = kind & ek::LENIENT;
        if lenient != 0 && !listing() {
            return;
        }
        let n = self.errs.iter().filter(|e| e.body == bi as u32 && e.kind & ek::LENIENT == lenient).count();
        if n < MAX_PER_BODY {
            self.errs.push(RawErr { body: bi as u32, kind, node, a, b });
        }
    }

    /// `type_err` at the node whose generation or item runs (`Infer::cur_node`).
    pub fn type_err_here(&mut self, bi: usize, kind: u8, a: u32, b: u32) {
        let node = self.inf.cur_node;
        self.type_err(bi, kind, node, a, b);
    }

    /// Records a user-facing error with a pre-formatted message (`ek::NO_METHOD`, `ek::UNRESOLVED`, `ek::NO_FIELD`,
    /// `ek::NO_STRUCT_FIELD`) at global node `node` without triggering `unsupported:`.
    pub fn user_err(&mut self, bi: usize, kind: u8, node: u32, msg: String) {
        let idx = self.err_msgs.len() as u32;
        self.err_msgs.push(msg);
        self.type_err(bi, kind, node, idx, 0);
    }

    /// After the last phase: the failed unifications by origin, and the items still pending.
    pub(crate) fn collect_errs(&mut self) {
        if !self.inf.fails.is_empty() {
            let mut fails = std::mem::take(&mut self.inf.fails);
            for &(o, a, b) in &fails {
                if let Some((bi, node)) = self.origin_loc(o) {
                    self.type_err(bi, ek::MISMATCH, node, a, b);
                }
            }
            fails.clear();
            if self.inf.fails.is_empty() {
                self.inf.fails = fails;
            }
        }
        // Mismatches with a side the header lowering left unsupported (`Infer::fail`): recorded whether listed or not,
        // their bodies' errors are lenient (`typed.rs`, rule 500); errors with `CONCORDE_STRICT_ALL=1`.
        if !self.inf.gaps.is_empty() {
            let mut gaps = std::mem::take(&mut self.inf.gaps);
            for &(o, a, b) in &gaps {
                let Some((bi, node)) = self.origin_loc(o) else { continue };
                if strict_all() {
                    self.type_err(bi, ek::MISMATCH, node, a, b);
                } else if self.errs.iter().filter(|e| e.body == bi as u32 && e.kind & ek::LENIENT != 0).count()
                    < MAX_PER_BODY
                {
                    self.errs.push(RawErr { body: bi as u32, kind: ek::MISMATCH | ek::LENIENT, node, a, b });
                }
            }
            gaps.clear();
            if self.inf.gaps.is_empty() {
                self.inf.gaps = gaps;
            }
        }
        for k in 0..self.alive.len() {
            let i = self.alive[k] as usize;
            let p = self.pend[i];
            if p.alive && (p.body as usize) < self.bi.len() && !self.part_of_parent(i) && !self.sizedness_left(i) {
                let node = self.pend_node(i);
                if p.kind == pk::OBLIG {
                    // Asked once more on the final types: a variable the last drain bound after the item's last try
                    // (`dyn Iterator<Item = _>: MetaSized`) may decide it.
                    let args = self.list(p.b);
                    self.use_eval = true;
                    let st = self.solve_trait(p.body as usize, p.a, &args, false);
                    self.use_eval = false;
                    match st {
                        Status::Ok => continue,
                        Status::No => self.type_err(p.body as usize, ek::OBLIG, node, p.a, p.b),
                        Status::Err => self.type_err(p.body as usize, ek::SOLVER, node, p.a, p.b),
                        // Ambiguous on types inference settled completely: the solver's gap (rustc decides it:
                        // overlapping impls of a `#[marker]` trait), not "type annotations needed"; off by default
                        // (rule 254).
                        _ if !self.args_open(&args) => {
                            self.type_err_off(p.body as usize, ek::STUCK, node, p.kind as u32, p.a)
                        }
                        _ => self.type_err(p.body as usize, ek::STUCK, node, p.kind as u32, p.a),
                    }
                    continue;
                }
                self.type_err(p.body as usize, ek::STUCK, node, p.kind as u32, UNSET);
            }
        }
    }

    #[inline]
    pub(crate) fn ref_pat_2024(&self, bi: usize) -> bool {
        self.crate_flag(bi, cf::REF_PAT_2024).unwrap_or_else(|| {
            self.crate_feature(bi, "ref_pat_eat_one_layer_2024")
                || self.crate_feature(bi, "ref_pat_eat_one_layer_2024_structural")
        })
    }

    /// Whether the errors at global node `g` of body `bi` belong to a group whose strict check is off by default
    /// (`CONCORDE_STRICT_ALL=1` turns it on): a destructuring assignment (`(a, .., b) = t`, `[c, ..] = a`, `(..) = t`),
    /// whose left side the checker types as an expression (a `..` is a `RangeFull`, `_` has no type), so its mismatches
    /// are its own; the lowering destructures by the right side's type (docs/TYPES.md, rule 253). Also a reference
    /// pattern under `ref_pat_eat_one_layer_2024` (rule 502).
    fn lenient(&self, bi: usize, g: u32) -> bool {
        if strict_all() {
            return false;
        }
        if g == UNSET {
            return false;
        }
        let b = self.bodies[bi];
        let mut n = g - self.bi[bi].base;
        // A reference pattern under the unstable `ref_pat_eat_one_layer_2024(_structural)`, which lets `&` / `&mut`
        // match an inherited reference (`Some(&mut x)` against `&mut Some(0)`): the checker has its stable rules only.
        if b.kind[n as usize] == k::PAT_REF && self.ref_pat_2024(bi) {
            return true;
        }
        for _ in 0..256 {
            let p = b.parent[n as usize];
            if p == UNSET {
                return false;
            }
            if b.kind[p as usize] == k::E_ASSIGN {
                // Any destructuring left side (`(a, b)`, `[c, ..]`, `S { x, .. }`, `(..)`, `(a, _)`), not a place.
                return matches!(
                    b.kind[(p + 1) as usize],
                    k::E_TUPLE | k::E_ARRAY | k::E_CALL | k::E_STRUCT | k::E_PAREN
                );
            }
            n = p;
        }
        false
    }

    /// A mismatch with a type parameter on one side in a crate that enables `trait_alias` (rule 501).
    fn alias_gap(&mut self, bi: usize, a: u32, b: u32) -> bool {
        if strict_all() || !self.has_feature(bi, cf::TRAIT_ALIAS, "trait_alias") {
            return false;
        }
        [a, b].into_iter().any(|t| {
            t != UNSET && t != 0 && t & CONST_TAG == 0 && {
                let r = self.resolve(t);
                self.s.tcx.flags(r) & concorde_ty::consts::tf::HAS_PARAM != 0
            }
        })
    }

    /// Whether type `t` of body `bi`, resolved and normalized, holds a construct the header lowering left unsupported
    /// (`{unsupported:impl-trait}`: a nested `impl Trait`, an `impl Trait` type alias, a default with const parameters).
    pub(crate) fn unsupported_side(&mut self, bi: usize, t: u32) -> bool {
        if t == UNSET || t == 0 || t & CONST_TAG != 0 {
            return false;
        }
        let r = self.resolve(t);
        let r = self.norm_now(bi, r);
        unsupported_leaf(&self.s.tcx, r)
    }

    /// Whether pending item `i` is a `Sized` / `MetaSized` / `PointeeSized` obligation on a type still unknown: rustc's
    /// implicit bounds, which hold for any type inference settles; a variable left in a node's type is reported as
    /// such (`ek::INFER_LEFT`).
    fn sizedness_left(&mut self, i: usize) -> bool {
        use concorde_ty::solve_cpu::consts::lk;
        let p = self.pend[i];
        if p.kind != pk::OBLIG || !matches!(self.w.lk(p.a), lk::SIZED | lk::META_SIZED | lk::POINTEE_SIZED) {
            return false;
        }
        let a0 = self.list_ref(p.b).first().copied().unwrap_or(UNSET);
        a0 != UNSET && self.is_unresolved_var(a0)
    }

    /// Whether one of `args` (resolved) still holds an inference variable.
    fn args_open(&mut self, args: &[u32]) -> bool {
        args.iter().any(|&a| {
            let r = self.resolve(a);
            r & CONST_TAG == 0 && self.s.tcx.flags(r) & concorde_ty::consts::tf::HAS_INFER != 0
        })
    }

    /// Whether pending item `i` is a pattern its parent pattern relates instead (a struct pattern's fields, the path
    /// of a struct or tuple-struct pattern): it never fires and is not undecided.
    fn part_of_parent(&self, i: usize) -> bool {
        let p = self.pend[i];
        if p.kind != pk::PAT || p.node == UNSET {
            return false;
        }
        let bi = p.body as usize;
        let b = self.bodies[bi];
        let n = p.node - self.bi[bi].base;
        let par = b.parent[n as usize];
        match b.kind[n as usize] {
            k::PAT_FIELD => true,
            k::PAT_PATH => {
                par != UNSET && par + 1 == n && matches!(b.kind[par as usize], k::PAT_STRUCT | k::PAT_TUPLE_STRUCT)
            }
            _ => false,
        }
    }

    /// The message of `e` (types resolved and printed now).
    pub(crate) fn err_msg(&mut self, e: &RawErr) -> String {
        let bi = e.body as usize;
        let ty = |c: &mut Self, t: u32| -> String {
            if t == UNSET || t == 0 {
                return "?".into();
            }
            if t & CONST_TAG != 0 {
                return "const".into();
            }
            let r = c.resolve(t);
            let r = c.norm_now(bi, r);
            anon_closures(Printer::new(c.s.tcx.view(), c.f).ty(r))
        };
        let path = |c: &Self, d: u32| c.f.paths.get(d as usize).cloned().unwrap_or_else(|| format!("def{d}"));
        match e.kind & !ek::LENIENT {
            ek::MISMATCH => format!("mismatched types: `{}` and `{}`", ty(self, e.a), ty(self, e.b)),
            ek::ARGS => format!("this call takes {} arguments but {} were supplied", e.b, e.a),
            ek::GAT_ARITY => format!("wrong number of generic arguments for associated type: expected {}, found {}", e.b, e.a),
            ek::GENERIC_KIND if e.a != 0 => "type provided when a constant was expected".into(),
            ek::GENERIC_KIND => "constant provided when a type was expected".into(),
            ek::OBLIG | ek::SOLVER => {
                let args = self.list(e.b);
                let tys: Vec<String> = args.iter().map(|&t| ty(self, t)).collect();
                let tr = path(self, e.a);
                let bound = match tys.split_first() {
                    Some((s, [])) => format!("`{s}: {tr}`"),
                    Some((s, rest)) => format!("`{s}: {tr}<{}>`", rest.join(", ")),
                    None => format!("`{tr}`"),
                };
                if e.kind == ek::OBLIG {
                    format!("the trait bound {bound} is not satisfied")
                } else {
                    format!("the checker could not decide whether {bound} holds")
                }
            }
            ek::PROJ => format!("cannot normalize `{}`", ty(self, e.a)),
            ek::CALL => format!("expected a function, found `{}`", ty(self, e.a)),
            ek::DEREF => format!("type `{}` cannot be dereferenced", ty(self, e.a)),
            ek::PAT => format!("mismatched types: this pattern does not match `{}`", ty(self, e.a)),
            ek::STUCK => {
                if e.b != UNSET {
                    format!("type annotations needed for `{}`", path(self, e.b))
                } else if e.node != UNSET {
                    let nk = human_node_kind(self.node_kind(e.node));
                    format!("type annotations needed: cannot infer type for this {nk}")
                } else {
                    "type annotations needed".to_string()
                }
            }
            ek::NO_METHOD
            | ek::UNRESOLVED
            | ek::NO_FIELD
            | ek::NO_STRUCT_FIELD
            | ek::CLOSURE_KIND
            | ek::PAT_BIND_MODE => {
                self.err_msgs.get(e.a as usize).cloned().unwrap_or_else(|| {
                    ek::NAMES.get((e.kind & !ek::LENIENT) as usize).copied().unwrap_or("?").to_string()
                })
            }
            k => ek::NAMES.get(k as usize).copied().unwrap_or("?").to_string(),
        }
    }
}

/// `{closure def120812}` printed as `{closure}`: a closure's stand-in def is numbered in its chunk before the import
/// renumbers it, by the worker's history, so the number differs between runs (a verdict's message is a result, which
/// must not depend on timing: gates.sh's check repeats with `CONCORDE_CHAOS`).
fn anon_closures(s: String) -> String {
    const PAT: &str = "{closure def";
    if !s.contains(PAT) {
        return s;
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s.as_str();
    while let Some(i) = rest.find(PAT) {
        out.push_str(&rest[..i]);
        out.push_str("{closure");
        rest = rest[i + PAT.len()..].trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out.push_str(rest);
    out
}

/// Whether type `t` holds a construct the header lowering left unsupported: `tf::HAS_UNSUPPORTED` (the GPU's
/// types), or an error leaf with a reason (`{unsupported:..}`; the CPU interner gives those `HAS_ERROR` only).
pub fn unsupported_leaf(tcx: &concorde_ty::solve_cpu::Tcx, t: u32) -> bool {
    use concorde_ty::consts::{tf, tk};
    let (mut stack, mut kids) = (vec![t], vec![]);
    for _ in 0..4096 {
        let Some(x) = stack.pop() else { return false };
        if x == UNSET || x == 0 || x & CONST_TAG != 0 {
            continue;
        }
        let fl = tcx.flags(x);
        if fl & tf::HAS_UNSUPPORTED != 0 || (tcx.kind(x) == tk::ERROR && tcx.ent(x)[1] != 0) {
            return true;
        }
        if fl & tf::HAS_ERROR != 0 {
            kids.clear();
            tcx.kids(x, &mut kids);
            stack.extend_from_slice(&kids);
        }
    }
    false
}

/// `CONCORDE_TYPE_ERRORS` is set: the lenient errors are recorded too (for the driver's list).
pub fn listing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_TYPE_ERRORS").is_some())
}

/// `CONCORDE_STRICT_ALL=1`: the groups `Chk::lenient` leaves out are errors too.
pub fn strict_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("CONCORDE_STRICT_ALL").is_some_and(|v| v == "1"))
}
