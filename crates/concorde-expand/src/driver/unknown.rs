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
use concorde_cpu::{FxMap, FxSet};

/// The built-in attributes (and the attribute macros of the prelude) of rustc 1.99. Those that begin with `rustc_`
/// are left out: rustc reserves all such names.
const BUILTIN: &str = "\
    align alloc_error_handler allow allow_internal_unsafe allow_internal_unstable automatically_derived bench cfg \
    cfg_accessible cfg_attr cfg_eval cfi_encoding cmse_nonsecure_call cmse_nonsecure_entry cold collapse_debuginfo \
    compiler_builtins const_continue coroutine coverage crate_name crate_type custom_mir debugger_visualizer \
    default_lib_allocator define_opaque deny deprecated derive derive_const doc eii eii_declaration expect \
    export_name export_stable feature ffi_const ffi_pure forbid fundamental global_allocator ignore inline \
    instruction_set instrument_fn lang link link_name link_ordinal link_section linkage loop_match macro_escape \
    macro_export macro_use marker may_dangle move_size_limit must_not_suspend must_use naked needs_allocator \
    needs_panic_runtime no_builtins no_core no_coverage no_implicit_prelude no_link no_main no_mangle no_sanitize \
    no_std non_exhaustive optimize panic_handler panic_runtime patchable_function_entry path pattern_complexity_limit \
    pin_v2 prelude_import proc_macro proc_macro_attribute proc_macro_derive profiler_runtime recursion_limit \
    reexport_test_harness_main register_attr register_tool repr sanitize should_panic stable start target_feature \
    test test_case test_runner thread_local track_caller type_length_limit unsafe_eii unstable \
    unstable_feature_bound unstable_removed used warn windows_subsystem";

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
        let n_syms = self.syms.len();
        let mut builtin = vec![0u64; n_syms / 64 + 1];
        let names = BUILTIN.split_whitespace().filter(|&n| n != "cfg_attr");
        for id in names.filter_map(|n| self.syms.peek(&self.src, n.as_bytes())) {
            builtin[id as usize / 64] |= 1 << (id % 64);
        }
        // Cache already-interned `rustc_*` attribute names so `kill_scan` does not push them into `odd_attrs.found`.
        for id in 0..n_syms as u32 {
            if self.syms.text(&self.src, id).starts_with(b"rustc_") {
                builtin[id as usize / 64] |= 1 << (id % 64);
            }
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
        let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
        let eii_names: std::sync::OnceLock<FxSet<u32>> = std::sync::OnceLock::new();
        let found = &self.odd_attrs.found;
        if found.len() >= 128 && self.pool.threads() > 1 {
            const CHUNK: usize = 64;
            let n_chunks = found.len().div_ceil(CHUNK);
            let mut per_chunk: Vec<Vec<(u32, String)>> = vec![Vec::new(); n_chunks];
            let slot_ptr = super::jobs::SyncSlotPtr::new(per_chunk.as_mut_ptr());
            let next = std::sync::atomic::AtomicUsize::new(0);
            self.par(n_chunks * 8, &|_| {
                let mut reg_cache: FxMap<usize, (FxSet<u32>, FxSet<u32>)> = FxMap::default();
                let mut parts = Vec::new();
                loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c >= n_chunks {
                        break;
                    }
                    let lo_i = c * CHUNK;
                    let hi_i = (lo_i + CHUNK).min(found.len());
                    let mut local = Vec::new();
                    for &attr in &found[lo_i..hi_i] {
                        if !checked(attr) {
                            continue;
                        }
                        let (lo, hi) = self.attr_content(attr as usize);
                        parts.clear();
                        self.push_attr(&cx, self.crate_of(attr) as usize, lo, hi, &mut parts);
                        for &(plo, phi) in &parts {
                            if let Some((tok, path)) =
                                self.unknown_attr(attr, plo, phi, &cx, &mut reg_cache, &eii_names)
                            {
                                local.push((tok, format!("cannot find attribute `{path}` in this scope")));
                            }
                        }
                    }
                    if !local.is_empty() {
                        // SAFETY: each chunk index `c` in `0..n_chunks` is claimed at most once.
                        unsafe { slot_ptr.write(c, local) };
                    }
                }
            });
            for chunk in per_chunk {
                out.extend(chunk);
            }
        } else {
            let mut reg_cache: FxMap<usize, (FxSet<u32>, FxSet<u32>)> = FxMap::default();
            let mut parts = Vec::new();
            for &attr in found.iter().filter(|&&a| checked(a)) {
                let (lo, hi) = self.attr_content(attr as usize);
                parts.clear();
                self.push_attr(&cx, self.crate_of(attr) as usize, lo, hi, &mut parts);
                for &(plo, phi) in &parts {
                    if let Some((tok, path)) = self.unknown_attr(attr, plo, phi, &cx, &mut reg_cache, &eii_names) {
                        out.push((tok, format!("cannot find attribute `{path}` in this scope")));
                    }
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
    fn unknown_attr(
        &self,
        attr: u32,
        lo: usize,
        hi: usize,
        cx: &CfgCx,
        reg_cache: &mut FxMap<usize, (FxSet<u32>, FxSet<u32>)>,
        eii_names: &std::sync::OnceLock<FxSet<u32>>,
    ) -> Option<(u32, String)> {
        let (segs, global, end) = self.pm_attr_path(lo, hi);
        let first_sym = segs.first()?.0;
        if segs.len() == 1 && !global && !self.odd_attrs.odd(first_sym) {
            return None;
        }
        let first = self.syms.text(&self.src, first_sym);
        let first = std::str::from_utf8(first).ok()?;
        let krate = self.crate_of(attr) as usize;
        if segs.len() == 1 && !global {
            // `#[unsafe(name)]`: require balanced parentheses wrapping a non-empty inner attribute.
            if first == "unsafe" {
                if end + 2 < hi
                    && self.toks.kind[end] == kind::OPEN_PAREN
                    && self.toks.kind[hi - 1] == kind::CLOSE_PAREN
                    && group_end(&self.toks.view(), end, hi) == hi - 1
                {
                    return self.unknown_attr(attr, end + 1, hi - 1, cx, reg_cache, eii_names);
                }
                return Some((lo as u32, "unsafe".to_string()));
            }
            if is_builtin(first) || self.is_helper(attr, first_sym, first) {
                return None;
            }
            let (_, reg_attrs) = reg_cache.entry(krate).or_insert_with(|| self.registered_in_crate(krate, cx));
            if reg_attrs.contains(&first_sym) {
                return None;
            }
        } else if !global {
            if TOOLS.contains(&first) {
                return None;
            }
            let (reg_tools, _) = reg_cache.entry(krate).or_insert_with(|| self.registered_in_crate(krate, cx));
            if reg_tools.contains(&first_sym) {
                return None;
            }
        }
        if self.resolve_path(attr, &segs, global).is_some() {
            return None;
        }
        let eiis = eii_names.get_or_init(|| self.collect_eii_names());
        if eiis.contains(&segs[segs.len() - 1].0) {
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

    /// Collects all `#[eii]` / `#[unsafe_eii]` implementation-attribute names across live arena attributes once.
    fn collect_eii_names(&self) -> FxSet<u32> {
        let a = &self.arena;
        let mut out = FxSet::default();
        for i in 0..a.len().min(self.dead.len()) {
            if a.kind(i) != k::ATTR || self.dead[i] != 0 {
                continue;
            }
            if !matches!(self.syms.text(&self.src, a.payload[i]), b"eii" | b"unsafe_eii" | b"core" | b"std") {
                continue;
            }
            let (lo, hi) = self.attr_content(i);
            let (segs, _, end) = self.pm_attr_path(lo, hi);
            let is_eii = segs.last().is_some_and(|s| matches!(self.syms.text(&self.src, s.0), b"eii" | b"unsafe_eii"));
            if !is_eii {
                continue;
            }
            if end + 1 < hi {
                if self.toks.kind[end + 1] == kind::IDENT {
                    out.insert(self.toks.aux[end + 1]);
                }
            } else {
                let p = a.parent[i];
                if p != NONE && (p as usize) < a.payload.len() && is_item_kind(a.kind(p as usize)) {
                    let sym = a.payload[p as usize];
                    if sym != NONE {
                        out.insert(sym);
                    }
                }
            }
        }
        out
    }

    /// Tool and attribute names registered on crate `krate` via `#![register_tool(..)]` and `#![register_attr(..)]`
    /// (including through active `#![cfg_attr(..)]` wrappers).
    fn registered_in_crate(&self, krate: usize, cx: &CfgCx) -> (FxSet<u32>, FxSet<u32>) {
        let a = &self.arena;
        let root = self.crates[krate].root as usize;
        let inner = |n: usize| a.children(n).take_while(|&c| a.kind(c) == k::ATTR);
        let list = a.children(root).filter(|&c| a.kind(c) == k::ITEM_LIST).flat_map(inner);
        let (mut tools, mut attrs) = (FxSet::default(), FxSet::default());
        let mut parts = vec![];
        for c in inner(root).chain(list) {
            if self.dead.get(c).copied().unwrap_or(0) != 0 {
                continue;
            }
            parts.clear();
            let (lo, hi) = self.attr_content(c);
            self.push_attr(cx, krate, lo, hi, &mut parts);
            for &(p_lo, p_hi) in &parts {
                if p_lo + 2 >= p_hi
                    || self.toks.kind[p_lo] != kind::IDENT
                    || self.toks.kind[p_lo + 1] != kind::OPEN_PAREN
                {
                    continue;
                }
                let target = match self.syms.text(&self.src, self.toks.aux[p_lo]) {
                    b"register_tool" => &mut tools,
                    b"register_attr" => &mut attrs,
                    _ => continue,
                };
                let close = group_end(&self.toks.view(), p_lo + 1, p_hi);
                for i in p_lo + 2..close {
                    if self.toks.kind[i] == kind::IDENT {
                        target.insert(self.toks.aux[i]);
                    }
                }
            }
        }
        (tools, attrs)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax_glue::Syn;
    use concorde_lex::cpu::CpuLexer;

    fn expand_and_check(code: &str) -> (Expander, Vec<(u32, String)>) {
        let bytes = code.as_bytes().to_vec();
        let fs = [0u32, bytes.len() as u32];
        let out = CpuLexer::new(1).lex_blocking(&bytes, &fs).unwrap();
        let mut toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        concorde_lex::mark_edition(&toks.kind, &mut toks.flags, &toks.aux, 2024);
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(1).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[out.file_token_start[0]]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let arena = parsed.arena.into_arena();
        let root = (0..arena.len())
            .find(|&i| arena.kind(i) == k::FILE && arena.parent[i] == NONE)
            .expect("file root") as u32;
        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena,
            crates: vec![CrateInfo {
                name: "testcrate".into(),
                edition: 2024,
                root,
                cfg: CfgSet::default(),
                env: vec![],
                deps: vec![],
            }],
        });
        ex.check_names_from(0);
        ex.start();
        ex.run(&mut syn, 32).unwrap();
        let errs = ex.unknown_names(false, None);
        (ex, errs)
    }

    #[test]
    fn root_eii_and_parentless_attr_do_not_panic() {
        let (mut ex, errs) = expand_and_check("#![eii]\n#[nope] fn f() {}\n");
        assert_eq!(errs.len(), 1, "expected only `nope`, got: {errs:?}");
        assert!(errs[0].1.contains("nope"), "{errs:?}");

        // Also simulate an orphan ATTR whose `parent[i] == NONE` directly in the arena (H5 OOB guard).
        let eii_attr = (0..ex.arena.len())
            .find(|&i| ex.arena.kind(i) == k::ATTR && ex.syms.text(&ex.src, ex.arena.payload[i]) == b"eii")
            .expect("eii attr");
        ex.arena.parent[eii_attr] = NONE;
        let errs2 = ex.unknown_names(false, None);
        assert_eq!(errs2.len(), 1, "parentless eii must not panic or mask `nope`: {errs2:?}");
        assert!(errs2[0].1.contains("nope"), "{errs2:?}");
    }

    #[test]
    fn cfg_attr_register_tool_register_attr_builtins_and_unsafe_parens() {
        let valid = r#"
#![feature(register_tool, register_attr, fn_align)]
#![cfg_attr(all(), register_tool(cfg_tool))]
#![cfg_attr(all(), register_attr(cfg_attr_ok))]
#![register_attr(direct_attr)]
#[cfg_tool::lint]
#[cfg_attr_ok]
#[direct_attr(args)]
#[align(16)]
#[no_coverage]
#[no_sanitize(address)]
#[cmse_nonsecure_entry]
#[cmse_nonsecure_call]
#[start]
#[unsafe(no_mangle)]
#[rustc_dummy_attr]
fn ok() {}
"#;
        let (ex, errs) = expand_and_check(valid);
        assert!(errs.is_empty(), "valid attrs rejected: {errs:?}");
        // L8: `rustc_dummy_attr` was pre-cached in `odd_attrs.builtin`, so `odd_attrs.found` should not contain it.
        let found_rustc = ex.odd_attrs.found.iter().any(|&a| {
            ex.syms.text(&ex.src, ex.arena.payload[a as usize]) == b"rustc_dummy_attr"
        });
        assert!(!found_rustc, "rustc_* attr should be cached in OddAttrs::builtin");

        let invalid = r#"
#![cfg_attr(any(), register_tool(off_tool))]
#![cfg_attr(any(), register_attr(off_attr))]
#[off_tool::lint]
#[off_attr]
#[unsafe = 1]
#[unsafe()]
#[unsafe]
fn bad() {}
"#;
        let (_, errs) = expand_and_check(invalid);
        let msgs: Vec<&str> = errs.iter().map(|(_, m)| m.as_str()).collect();
        assert_eq!(
            msgs,
            vec![
                "cannot find attribute `off_tool::lint` in this scope",
                "cannot find attribute `off_attr` in this scope",
                "cannot find attribute `unsafe` in this scope",
                "cannot find attribute `unsafe` in this scope",
                "cannot find attribute `unsafe` in this scope",
            ],
            "{errs:?}"
        );
    }
}
