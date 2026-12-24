//! Names nothing was found for: a macro call, an attribute or a derive that no definition fits is an error, as in
//! rustc.
//!
//! Nothing is looked up twice for that, and there is no pass over the nodes. The rounds leave the calls they cannot
//! resolve in their queues, a derive or an expansion that failed is among the notes (`Expander::diags`), and the scan of
//! new nodes (`kill_scan`) sets aside the attributes whose first word is no built-in attribute's name: attribute macros,
//! derive helpers, tools' attributes and `cfg_attr`s, and whatever means nothing. What is still there when all is
//! expanded is looked at once more here.

use super::attrs::is_item_kind;
use super::*;
use crate::cfg::CfgCx;

/// The built-in attributes (and the attribute macros of the prelude) of rustc 1.99. Those that begin with `rustc_`
/// are left out: rustc reserves all such names.
const BUILTIN: &str = "\
    alloc_error_handler allow allow_internal_unsafe allow_internal_unstable automatically_derived bench cfg \
    cfg_accessible cfg_attr cfg_eval cfi_encoding cold collapse_debuginfo compiler_builtins const_continue coroutine \
    coverage crate_name crate_type custom_mir debugger_visualizer default_lib_allocator define_opaque deny \
    deprecated derive derive_const doc eii eii_declaration expect export_name export_stable feature ffi_const \
    ffi_pure forbid fundamental global_allocator ignore inline instruction_set instrument_fn lang link link_name \
    link_ordinal link_section linkage loop_match macro_escape macro_export macro_use marker may_dangle \
    move_size_limit must_not_suspend must_use naked needs_allocator needs_panic_runtime no_builtins no_core \
    no_implicit_prelude no_link no_main no_mangle no_std non_exhaustive optimize panic_handler panic_runtime \
    patchable_function_entry path pattern_complexity_limit pin_v2 prelude_import proc_macro proc_macro_attribute \
    proc_macro_derive profiler_runtime recursion_limit reexport_test_harness_main register_tool repr sanitize \
    should_panic stable target_feature test test_case test_runner thread_local track_caller type_length_limit \
    unsafe_eii unstable unstable_feature_bound unstable_removed used warn windows_subsystem";

/// Modules of attributes that belong to tools: rustc takes any path into them. (`#![register_tool(..)]` adds to them.)
const TOOLS: [&str; 5] = ["clippy", "diagnostic", "miri", "rust_analyzer", "rustfmt"];

/// Which attributes the scan sets aside, and those it did.
#[derive(Default)]
pub(crate) struct OddAttrs {
    /// The first crate whose names are checked (std's own are not); none while `builtin` is empty.
    from: usize,
    /// A bit for the symbol of each built-in attribute.
    builtin: Vec<u64>,
    pub(super) found: Vec<u32>,
}

impl OddAttrs {
    /// Whether an attribute of the first word `name` may be an unknown one, if its crate is checked.
    #[inline]
    pub(super) fn odd(&self, name: u32) -> bool {
        let word = self.builtin.get(name as usize / 64).copied().unwrap_or(0);
        word >> (name % 64) & 1 == 0 && !self.builtin.is_empty()
    }

    pub(super) fn checks(&self, krate: usize) -> bool {
        !self.builtin.is_empty() && krate >= self.from
    }
}

fn is_builtin(name: &str) -> bool {
    name.starts_with("rustc_") || BUILTIN.split_whitespace().any(|n| n == name)
}

impl Expander {
    /// Has the names in the crates from `first` on checked (`unknown_names`). Call it before those crates are scanned.
    pub fn check_names_from(&mut self, first: u16) {
        self.syms.prepare(&self.src);
        // (What a `cfg_attr` holds is not known yet. A name that is no symbol yet is set aside when it turns up, and
        // found in `BUILTIN` later.)
        let mut builtin = vec![0u64; self.syms.len() / 64 + 1];
        let names = BUILTIN.split_whitespace().filter(|&n| n != "cfg_attr");
        for id in names.filter_map(|n| self.syms.peek(&self.src, n.as_bytes())) {
            builtin[id as usize / 64] |= 1 << (id % 64);
        }
        self.odd_attrs = OddAttrs { from: first as usize, builtin, found: vec![] };
    }

    /// The names nothing was found for and the expansions that failed, once everything is expanded: a token each
    /// (`NONE`: no place is known) and what to say. `bodies`: those in function bodies were expanded too. `limit`: only
    /// in the crates before this one.
    pub fn unknown_names(&self, bodies: bool, limit: Option<u16>) -> Vec<(u32, String)> {
        let mut out: Vec<(u32, String)> = vec![];
        let checked = |node: u32| {
            let krate = self.crate_of(node);
            self.odd_attrs.checks(krate as usize) && limit.is_none_or(|l| krate < l) && self.is_kept(node)
        };
        for d in self.diags.iter().filter(|d| d.node != NONE && checked(d.node)) {
            let msg = d.msg.split(" (arm statuses").next().unwrap_or(&d.msg);
            let name = msg.strip_prefix("cannot find derive macro `").and_then(|m| m.split('`').next());
            let tok = name.and_then(|n| self.derive_token(d.node as usize, n));
            out.push((tok.unwrap_or(self.arena.tok_lo[d.node as usize]), msg.to_string()));
        }
        let in_bodies = if bodies { &self.body_pending[..] } else { &[] };
        for &node in self.pending.iter().chain(in_bodies) {
            if !self.exp_of.contains_key(&node)
                && checked(node)
                && let Some(call) = self.call_of_node(node)
            {
                let words = (call.path_tok as usize..call.args.0).map(|i| self.tok_text(i));
                let path: String = words.take_while(|w| w != "!").collect();
                out.push((call.path_tok, format!("cannot find macro `{path}` in this scope")));
            }
        }
        for &attr in self.odd_attrs.found.iter().filter(|&&a| checked(a)) {
            let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
            let (lo, hi) = self.attr_content(attr as usize);
            let mut parts = vec![];
            self.push_attr(&cx, self.crate_of(attr) as usize, lo, hi, &mut parts);
            for (lo, hi) in parts {
                if let Some((tok, path)) = self.unknown_attr(attr, lo, hi) {
                    out.push((tok, format!("cannot find attribute `{path}` in this scope")));
                }
            }
        }
        out
    }

    /// Whether node `n` is still part of the program: not removed by a `#[cfg]`, and in no item, statement or
    /// expression that an attribute macro replaced.
    fn is_kept(&self, n: u32) -> bool {
        let a = &self.arena;
        let mut n = n;
        while self.dead[n as usize] == 0 {
            let p = a.parent[n as usize];
            if p == NONE {
                return true;
            }
            let is_macro =
                matches!(a.kind(p as usize), k::MACRO_CALL | k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO);
            // (What stands in its place hangs off it too, but comes later than its own nodes.)
            if !is_macro
                && (n as usize) < a.end(p as usize)
                && self.exp_of.get(&p).is_some_and(|&e| self.expansions[e as usize].macro_id != NONE)
            {
                return false;
            }
            n = p;
        }
        false
    }

    /// The attribute path `lo..`, its first token and how it is written, if it names nothing.
    fn unknown_attr(&self, attr: u32, lo: usize, hi: usize) -> Option<(u32, String)> {
        let (segs, global, end) = self.pm_attr_path(lo, hi);
        let first = self.syms.text(&self.src, segs.first()?.0);
        let first = std::str::from_utf8(first).ok()?;
        if segs.len() == 1 && !global {
            // `#[unsafe(name)]`
            if first == "unsafe" && end + 1 < hi {
                return self.unknown_attr(attr, end + 1, hi - 1);
            }
            if is_builtin(first) || self.is_helper(attr, segs[0].0, first) {
                return None;
            }
        } else if TOOLS.contains(&first) || self.registered_tool(attr, segs[0].0) {
            return None;
        }
        if self.resolve_path(attr, &segs, global).is_some() || self.is_eii_name(segs[segs.len() - 1].0) {
            return None;
        }
        Some((lo as u32, (lo..end).map(|i| self.tok_text(i)).collect()))
    }

    /// Whether `name` is an attribute that a derive on the item around `attr` takes.
    fn is_helper(&self, attr: u32, name: u32, text: &str) -> bool {
        let mut n = self.arena.parent[attr as usize];
        while n != NONE && !is_item_kind(self.arena.kind(n as usize)) {
            n = self.arena.parent[n as usize];
        }
        if n == NONE {
            return false;
        }
        let of: &[&str] = match text {
            "default" => &["Default"],
            "pointee" => &["CoercePointee"],
            "coerce_shared" => &["CoerceShared"],
            _ => &[],
        };
        self.is_derive_helper_of(n as usize, name, None)
            || (!of.is_empty()
                && crate::derive::derive_list(self, n as usize).iter().any(|(d, _)| of.contains(&d.as_str())))
    }

    /// Whether an `#[eii]` item gives `name` to the attribute of its implementations: its own name, or the one in
    /// parentheses. (Which item is meant is found when names are resolved. Asked only before an error.)
    fn is_eii_name(&self, name: u32) -> bool {
        let a = &self.arena;
        (0..a.len().min(self.dead.len())).any(|i| {
            if a.kind(i) != k::ATTR || self.dead[i] != 0 {
                return false;
            }
            if !matches!(self.syms.text(&self.src, a.payload[i]), b"eii" | b"unsafe_eii" | b"core" | b"std") {
                return false;
            }
            let (lo, hi) = self.attr_content(i);
            let (segs, _, end) = self.pm_attr_path(lo, hi);
            let is_eii = segs.last().is_some_and(|s| matches!(self.syms.text(&self.src, s.0), b"eii" | b"unsafe_eii"));
            is_eii
                && if end + 1 < hi { self.toks.aux[end + 1] == name } else { a.payload[a.parent[i] as usize] == name }
        })
    }

    /// Whether the crate of `attr` has a `#![register_tool(..)]` with `name`.
    fn registered_tool(&self, attr: u32, name: u32) -> bool {
        let a = &self.arena;
        let root = self.crates[self.crate_of(attr) as usize].root as usize;
        let inner = |n: usize| a.children(n).take_while(|&c| a.kind(c) == k::ATTR);
        let list = a.children(root).filter(|&c| a.kind(c) == k::ITEM_LIST).flat_map(inner);
        inner(root).chain(list).any(|c| {
            let (lo, hi) = self.attr_content(c);
            lo < hi
                && self.tok_text(lo) == "register_tool"
                && (lo + 1..hi).any(|i| self.toks.kind[i] == kind::IDENT && self.toks.aux[i] == name)
        })
    }

    /// The token of `name` in the derives of `item`.
    fn derive_token(&self, item: usize, name: &str) -> Option<u32> {
        let a = &self.arena;
        let last = name.rsplit("::").next().unwrap_or(name);
        a.children(item).take_while(|&c| a.kind(c) == k::ATTR).find_map(|c| {
            let (lo, hi) = self.attr_content(c);
            (lo..hi).find(|&i| self.tok_text(i) == last).map(|i| i as u32)
        })
    }
}
