//! The canonical type syntax of `crates/concorde-oracle/FORMAT.md`, regions erased, so dumps diff against
//! `concorde-oracle --sigs` (after the same erasure of the oracle's text).

use crate::consts::{ABI_NAMES, CONST_TAG, FLOAT_NAMES, INT_NAMES, UINT_NAMES, ck, err, fnh, tk, ty};
use crate::interner::TcxView;

/// Names the printer needs (implemented by the harness over the symbol table and the resolver's defs).
pub trait Names {
    /// Text of a symbol (type parameter names, assoc item names).
    fn sym(&self, sym: u32) -> String;
    /// `krate::module::Name` of a def.
    fn def_path(&self, def: u32) -> String;
    /// Last segment of a def's path.
    fn def_name(&self, def: u32) -> String;
    /// The def an assoc item sits in (its trait or impl).
    fn parent_def(&self, def: u32) -> u32;
    /// Total number of generic arguments of a def (parent's included; `Self` counts for traits).
    fn generics_count(&self, def: u32) -> usize;
    /// The number of lifetime parameters `def` declares (`type_name` prints each as `'_`).
    fn lifetimes(&self, _def: u32) -> usize {
        0
    }
}

/// A closure type's name for `std::any::type_name` (`Printer::rust_names`): the fn it is in (with its generic
/// arguments), how deep it is among the closure-like expressions there (`::{{closure}}` per level), and whether it is
/// the by-move future of an `async` closure (`::{{call_once}}`).
pub type ClosureName<'a> = &'a dyn Fn(u32) -> Option<(String, u32, bool)>;

/// How many generic arguments of the ADT type `id` `std::any::type_name` prints (`Printer::own_args`): its trailing
/// arguments equal to their defaults are left out (`Vec<u8>`, not `Vec<u8, Global>`); `None` prints them all.
pub type OwnArgs<'a> = &'a dyn Fn(u32) -> Option<usize>;

pub struct Printer<'a> {
    pub view: TcxView<'a>,
    pub names: &'a dyn Names,
    /// Nesting of the type being printed (`MAX_DEPTH` bounds it).
    depth: std::cell::Cell<u32>,
    /// `std::any::type_name`'s spelling of fn items and closures (rustc's `type_name` printer).
    rust: Option<ClosureName<'a>>,
    /// `std::any::type_name`'s ADT arguments without trailing defaults.
    own: Option<OwnArgs<'a>>,
    /// `type_name`'s `&'_ T` for a reference whose region a binder binds (`for<'a> fn(&'a u32)` prints
    /// `fn(&'_ u32)`, `fn(&'static u32)` `fn(&u32)`): the steps (`binder.rs`) of the bound regions below the type being
    /// printed, relative to it.
    bound: std::cell::RefCell<Vec<Vec<u32>>>,
}

/// Bounds of one printed type: its text and its nesting. A type that shares subterms (a DAG) prints in exponential
/// space; past these it ends in `…` instead of taking the machine's memory.
pub const MAX_TEXT: usize = 1 << 16;
const MAX_DEPTH: u32 = 256;

impl<'a> Printer<'a> {
    pub fn new(view: impl Into<TcxView<'a>>, names: &'a dyn Names) -> Self {
        Printer {
            view: view.into(),
            names,
            depth: std::cell::Cell::new(0),
            rust: None,
            own: None,
            bound: Default::default(),
        }
    }

    /// `std::any::type_name`'s spelling: fn items as their paths, closures as `owner::{{closure}}`.
    pub fn rust_names(mut self, closures: ClosureName<'a>) -> Self {
        self.rust = Some(closures);
        self
    }

    /// ADT arguments as `std::any::type_name` prints them: without the trailing ones equal to their defaults.
    pub fn own_args(mut self, own: OwnArgs<'a>) -> Self {
        self.own = Some(own);
        self
    }

    pub fn ty(&self, id: u32) -> String {
        let mut s = String::new();
        self.ty_into(id, &mut s);
        s
    }

    /// A generic argument: a type, or a tagged const.
    pub fn arg(&self, e: u32, out: &mut String) {
        if e & CONST_TAG != 0 && e != u32::MAX {
            self.konst_into(e & !CONST_TAG, out);
        } else {
            self.ty_into(e, out);
        }
    }

    pub fn args(&self, list: u32) -> String {
        let mut s = String::new();
        self.arg_list(self.view.list(list), "", "", &mut s);
        s
    }

    /// `open`, the elements separated by `, `, `close`; nothing for no elements.
    pub(crate) fn arg_list(&self, elems: &[u32], open: &str, close: &str, out: &mut String) {
        self.kids_at(elems, 0, open, close, out, &[]);
    }

    /// `arg_list` of the kids `base..` of a type whose bound region steps are `here` (`bound`).
    fn kids_at(&self, elems: &[u32], base: u32, open: &str, close: &str, out: &mut String, here: &[Vec<u32>]) {
        if elems.is_empty() {
            return;
        }
        out.push_str(open);
        for (i, &e) in elems.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            self.at_kid(here, base + i as u32, || self.arg(e, out));
        }
        out.push_str(close);
    }

    /// Runs `f` (printing kid `i` of a type whose bound region steps are `here`) with the kid's steps in `bound`.
    fn at_kid(&self, here: &[Vec<u32>], i: u32, f: impl FnOnce()) {
        let kid: Vec<Vec<u32>> = here.iter().filter(|s| s.len() > 1 && s[0] == i).map(|s| s[1..].to_vec()).collect();
        let outer = self.bound.replace(kid);
        f();
        self.bound.replace(outer);
    }

    pub fn def_args(&self, def: u32, list: u32, out: &mut String) {
        out.push_str(&self.names.def_path(def));
        self.arg_list(self.view.list(list), "<", ">", out);
    }

    /// Whether `out` reached the printing bounds (it then ends in `…`).
    fn over(&self, out: &mut String) -> bool {
        if out.len() < MAX_TEXT && self.depth.get() < MAX_DEPTH {
            return false;
        }
        if !out.ends_with('…') {
            out.push('…');
        }
        true
    }

    pub fn ty_into(&self, id: u32, out: &mut String) {
        if self.over(out) {
            return;
        }
        self.depth.set(self.depth.get() + 1);
        self.ty_inner(id, out);
        self.depth.set(self.depth.get() - 1);
    }

    fn ty_inner(&self, id: u32, out: &mut String) {
        if id == 0 || id as usize >= self.view.n_types {
            out.push_str("{invalid}");
            return;
        }
        let e = self.view.ty(id);
        let v = &self.view;
        // The bound regions below this type (`type_name` only): the caller's, and those of its own binder.
        let mut here = self.bound.take();
        if self.rust.is_some() && matches!(e.kind, tk::FN_PTR | tk::DYN) && e.b != 0 {
            here.extend(crate::binder::entries(v.list(e.b)).into_iter().map(|(_, s)| s.to_vec()));
        }
        let here = &here[..];
        match e.kind {
            tk::BOOL => out.push_str("bool"),
            tk::CHAR => out.push_str("char"),
            tk::STR => out.push_str("str"),
            tk::NEVER => out.push('!'),
            tk::INT => out.push_str(INT_NAMES[e.a as usize]),
            tk::UINT => out.push_str(UINT_NAMES[e.a as usize]),
            tk::FLOAT => out.push_str(FLOAT_NAMES[e.a as usize]),
            tk::TUPLE => {
                let l = v.list(e.a);
                out.push('(');
                self.kids_at(l, 0, "", "", out, here);
                if l.len() == 1 {
                    out.push(',');
                }
                out.push(')');
            }
            tk::ARRAY => {
                out.push('[');
                self.at_kid(here, 0, || self.ty_into(e.a, out));
                out.push_str("; ");
                self.konst_into(e.b, out);
                out.push(']');
            }
            tk::SLICE => {
                out.push('[');
                self.at_kid(here, 0, || self.ty_into(e.a, out));
                out.push(']');
            }
            tk::PTR_CONST | tk::PTR_MUT => {
                out.push_str(if e.kind == tk::PTR_MUT { "*mut " } else { "*const " });
                self.at_kid(here, 0, || self.ty_into(e.a, out));
            }
            tk::REF | tk::REF_MUT => {
                let bound = here.iter().any(|s| s[..] == [crate::binder::R]);
                out.push_str(match (e.kind == tk::REF_MUT, bound) {
                    (true, false) => "&mut ",
                    (false, false) => "&",
                    (true, true) => "&'_ mut ",
                    (false, true) => "&'_ ",
                });
                self.at_kid(here, 0, || self.ty_into(e.a, out));
            }
            // A fn item whose path goes through an impl: the caller names it (`krate::S<_>::m::f`, `<S as Tr>::m`).
            tk::FN_DEF if self.rust.is_some_and(|f| f(id).is_some()) => {
                out.push_str(&self.rust.unwrap()(id).unwrap().0)
            }
            tk::FN_DEF if self.rust.is_some() => self.def_args(e.a, e.b, out),
            tk::FN_DEF | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE => {
                out.push_str(match e.kind {
                    tk::FN_DEF => "{fn ",
                    tk::ALIAS_OPAQUE => "{opaque ",
                    tk::ALIAS_INHERENT => "{inherent ",
                    _ => "{alias ",
                });
                self.def_args(e.a, e.b, out);
                out.push('}');
            }
            tk::FN_PTR => self.fn_sig_at(e.a, out, here),
            tk::CLOSURE if self.rust.is_some_and(|f| f(id).is_some()) => {
                let (owner, levels, once) = self.rust.unwrap()(id).unwrap();
                out.push_str(&owner);
                for _ in 0..levels {
                    out.push_str("::{{closure}}");
                }
                if once {
                    out.push_str("::{{call_once}}");
                }
            }
            tk::CLOSURE => {
                // The own kind, signature and upvar arguments are implied: only the parent's are printed.
                out.push_str("{closure ");
                out.push_str(&self.names.def_path(e.a));
                let l = v.list(e.b);
                self.arg_list(&l[..l.len().saturating_sub(3)], "<", ">", out);
                out.push('}');
            }
            // A type declared in a method's body: the caller names it through the impl.
            tk::ADT if self.rust.is_some_and(|f| f(id).is_some()) => out.push_str(&self.rust.unwrap()(id).unwrap().0),
            tk::ADT if self.rust.is_some() => self.rust_args(id, e.a, self.view.list(e.b), out, here),
            tk::ADT => self.def_args(e.a, e.b, out),
            tk::FOREIGN => out.push_str(&self.names.def_path(e.a)),
            tk::DYN => self.dyn_ty(e.a, out, here),
            tk::PARAM => out.push_str(&self.names.sym(e.b)),
            tk::ALIAS_PROJ => self.projection(e.a, v.list(e.b), out),
            tk::INFER => out.push('_'),
            tk::ERROR => {
                if e.a == 0 {
                    out.push_str("{error}");
                } else {
                    out.push_str(&format!("{{unsupported:{}}}", err::NAMES.get(e.a as usize).unwrap_or(&"?")));
                }
            }
            _ => out.push_str("{?}"),
        }
    }

    /// `[unsafe ][extern "abi" ]fn(A, B[, ...]) -> R` of a `FN_PTR` list `[header, inputs.., output]`.
    fn fn_sig_at(&self, list: u32, out: &mut String, here: &[Vec<u32>]) {
        let l = self.view.list(list);
        let hdr = l[0];
        if hdr & fnh::UNSAFE != 0 {
            out.push_str("unsafe ");
        }
        let abi = (hdr >> fnh::ABI_SHIFT) as usize;
        if abi != 0 {
            out.push_str(&format!("extern \"{}\" ", ABI_NAMES[abi.min(ABI_NAMES.len() - 1)]));
        }
        out.push_str("fn(");
        let inputs = &l[1..l.len() - 1];
        self.kids_at(inputs, 0, "", "", out, here);
        if hdr & fnh::VARIADIC != 0 {
            out.push_str(if inputs.is_empty() { "..." } else { ", ..." });
        }
        out.push(')');
        let ret = l[l.len() - 1];
        if ret != ty::UNIT {
            out.push_str(" -> ");
            self.at_kid(here, inputs.len() as u32, || self.ty_into(ret, out));
        }
    }

    /// `type_name`'s `Path<'_, .., A, B>` of the ADT type `id` (`def` with `args`): a `'_` per lifetime parameter, the
    /// arguments the caller's `own_args` counts (trailing ones equal to their defaults left out, as rustc's
    /// `generic_args_to_print`).
    fn rust_args(&self, id: u32, def: u32, args: &[u32], out: &mut String, here: &[Vec<u32>]) {
        out.push_str(&self.names.def_path(def));
        let n = self.own.and_then(|f| f(id)).unwrap_or(args.len()).min(args.len());
        let lts = self.names.lifetimes(def);
        if lts == 0 && n == 0 {
            return;
        }
        out.push('<');
        for i in 0..lts {
            out.push_str(if i > 0 { ", '_" } else { "'_" });
        }
        for (i, &a) in args[..n].iter().enumerate() {
            if i > 0 || lts > 0 {
                out.push_str(", ");
            }
            self.at_kid(here, i as u32, || self.arg(a, out));
        }
        out.push('>');
    }

    /// `type_name`'s sugar of a `dyn Fn*` principal: `Fn(A, B) -> R` (`-> ()` left out), when its one argument is the
    /// inputs' tuple and its only binding is `Output`.
    fn rust_fn_sugar(&self, principal: u32, args: &[u32], binds: &[u32], out: &mut String, here: &[Vec<u32>]) -> bool {
        let path = self.names.def_path(principal);
        let sugar = matches!(
            path.as_str(),
            "core::ops::function::Fn" | "core::ops::function::FnMut" | "core::ops::function::FnOnce"
        );
        if !sugar || args.len() != 1 || args[0] & CONST_TAG != 0 || self.view.ty(args[0]).kind != tk::TUPLE {
            return false;
        }
        let out_ty = match binds {
            [] => None,
            [item, term] if self.names.def_name(*item) == "Output" && term & CONST_TAG == 0 => Some(*term),
            _ => return false,
        };
        out.push_str(&path);
        out.push('(');
        // The inputs' tuple is kid 0, the output kid 1 (`binder.rs`).
        let ins: Vec<Vec<u32>> = here.iter().filter(|s| s.len() > 1 && s[0] == 0).map(|s| s[1..].to_vec()).collect();
        self.kids_at(self.view.list(self.view.ty(args[0]).a), 0, "", "", out, &ins);
        out.push(')');
        if let Some(r) = out_ty.filter(|&r| r != ty::UNIT) {
            out.push_str(" -> ");
            self.at_kid(here, 1, || self.ty_into(r, out));
        }
        true
    }

    /// `dyn Principal<Args, Assoc = T> + Auto1 + Auto2` of a dyn list `[principal | NONE, #autos, autos.., #args, args..,
    /// #bindings, (item, term)..]`: bindings sorted by their text, autos by path.
    fn dyn_ty(&self, list: u32, out: &mut String, here: &[Vec<u32>]) {
        let l = self.view.list(list);
        out.push_str("dyn ");
        let mut first = true;
        let na = l[1] as usize;
        let (autos, rest) = (&l[2..2 + na], &l[2 + na..]);
        let nargs = rest[0] as usize;
        let (args, rest) = (&rest[1..1 + nargs], &rest[1 + nargs..]);
        let nb = rest[0] as usize;
        if l[0] != u32::MAX && self.rust.is_some() && self.rust_fn_sugar(l[0], args, &rest[1..1 + 2 * nb], out, here) {
            first = false;
        } else if l[0] != u32::MAX {
            out.push_str(&self.names.def_path(l[0]));
            if self.rust.is_some() {
                for i in 0..self.names.lifetimes(l[0]) {
                    out.push_str(if i > 0 { ", '_" } else { "<'_" });
                }
            }
            let lts = if self.rust.is_some() { self.names.lifetimes(l[0]) } else { 0 };
            let mut items: Vec<String> = args
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    let mut s = String::new();
                    self.at_kid(here, i as u32, || self.arg(a, &mut s));
                    s
                })
                .collect();
            let mut binds: Vec<String> = (0..nb)
                .map(|i| {
                    let mut s = format!("{} = ", self.names.def_name(rest[1 + 2 * i]));
                    self.at_kid(here, (nargs + i) as u32, || self.arg(rest[2 + 2 * i], &mut s));
                    s
                })
                .collect();
            binds.sort();
            items.extend(binds);
            match (lts, items.is_empty()) {
                (0, false) => out.push_str(&format!("<{}>", items.join(", "))),
                (0, true) => {}
                (_, false) => out.push_str(&format!(", {}>", items.join(", "))),
                (_, true) => out.push('>'),
            }
            first = false;
        }
        let mut paths: Vec<String> = autos.iter().map(|&d| self.names.def_path(d)).collect();
        paths.sort();
        for p in paths {
            if !first {
                out.push_str(" + ");
            }
            first = false;
            out.push_str(&p);
        }
    }

    /// `<Self as Trait<Args>>::Name<OwnArgs>` for assoc item `item` applied to `args`.
    pub fn projection(&self, item: u32, args: &[u32], out: &mut String) {
        let trait_id = self.names.parent_def(item);
        let n = self.names.generics_count(trait_id).min(args.len());
        let (head, own) = args.split_at(n);
        out.push('<');
        if let Some(&s) = head.first() {
            self.arg(s, out);
        }
        out.push_str(" as ");
        out.push_str(&self.names.def_path(trait_id));
        self.arg_list(head.get(1..).unwrap_or(&[]), "<", ">", out);
        out.push_str(">::");
        out.push_str(&self.names.def_name(item));
        self.arg_list(own, "<", ">", out);
    }

    pub fn konst_into(&self, c: u32, out: &mut String) {
        if self.over(out) {
            return;
        }
        let l = self.view.list(c);
        match l[0] {
            ck::VALUE => {
                let t = l[1];
                let e = self.view.ty(t);
                if l.len() >= 6 {
                    let v = (l[2] as u128) | ((l[3] as u128) << 32) | ((l[4] as u128) << 64) | ((l[5] as u128) << 96);
                    if e.kind == tk::INT {
                        out.push_str(&(v as i128).to_string());
                    } else {
                        out.push_str(&v.to_string());
                    }
                } else {
                    let (lo, hi) = (l[2] as u64, l[3] as u64);
                    let v = lo | hi << 32;
                    match e.kind {
                        tk::BOOL => out.push_str(if v != 0 { "true" } else { "false" }),
                        tk::CHAR => out.push_str(&format!("{:?}", char::from_u32(v as u32).unwrap_or('?'))),
                        tk::INT => {
                            let bits = [8u32, 16, 32, 64, 128, 64][e.a as usize];
                            let sh = 64 - bits.min(64);
                            out.push_str(&(((v << sh) as i64) >> sh).to_string());
                        }
                        _ => out.push_str(&v.to_string()),
                    }
                }
            }
            ck::PARAM => out.push_str(&self.names.sym(l[2])),
            ck::UNEVAL => out.push_str("{const ..}"),
            ck::INFER => out.push('_'),
            _ => {
                if l[1] != 0 {
                    out.push_str(&format!("{{unsupported:{}}}", err::NAMES.get(l[1] as usize).unwrap_or(&"?")));
                } else {
                    out.push_str("{const-error}");
                }
            }
        }
    }
}
