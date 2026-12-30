//! Proc macros (`docs/ARCHITECTURE.md`, "Proc macros"). A program's proc-macro crates are compiled from source into a
//! *host* executable earlier in the same build; this module is the expander's side of running them:
//!
//! * In the program's build each proc-macro crate is a *stub crate* whose root holds one `#[macro_export]
//!   macro_rules!` per macro, so `extern crate`, `use`, `#[macro_use]` and paths find them as they find other macros;
//!   a call resolved to a stub crate's macro is sent to the host (`PmHost`) instead of being transcribed.
//! * Derives (`#[derive(Name)]` naming a stub's derive), attributes (an item's attribute naming a stub's attribute
//!   macro: the item is replaced by the output) and function-like calls in items and bodies (`invoke.rs`).
//! * The tokens go to the host as `PmTok`s: rustc's view of them (spacing from the source, a span per token: its
//!   bytes, syntax context and file); the output comes back the same way and is appended with each token's span's
//!   context (`output.rs`). What the host asks while a macro runs (lexing text, where a span is) is answered from the
//!   expander (`services.rs`).
//! * In the host's own build, each proc-macro crate gets a function listing its macros (`decls.rs`), as rustc's
//!   proc-macro harness gives it its declarations.

mod decls;
mod input;
mod invoke;
mod output;
mod services;
mod turn;

use concorde_cpu::{FxMap, FxSet};

pub(crate) use input::Piece;
pub use input::literal_parts;
pub(crate) use invoke::{HeldItems, PreparedBodyPm};
pub(crate) use output::StagedPmOut;
pub use output::lit_text;
pub use services::span_text;

/// A span as the host sees it: global byte range in the expander's source, syntax context, file (`NO_FILE`: synthesized
/// text).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PmSpan {
    pub lo: u32,
    pub hi: u32,
    pub ctx: u32,
    pub file: u32,
}

pub const NO_FILE: u32 = u32::MAX;

/// Token tags of a `PmTok`.
pub mod tag {
    pub const IDENT: u8 = 0;
    pub const LIFETIME: u8 = 1;
    pub const LIT: u8 = 2;
    pub const OP: u8 = 3;
    pub const OPEN: u8 = 4;
    pub const CLOSE: u8 = 5;
    pub const DOC: u8 = 6;
}

/// Spacing after a token, as rustc's lexer records it.
pub mod spacing {
    pub const ALONE: u8 = 0;
    pub const JOINT: u8 = 1;
    pub const JOINT_HIDDEN: u8 = 2;
}

/// Delimiters (the bridge's numbering).
pub mod delim {
    pub const PAREN: u8 = 0;
    pub const BRACE: u8 = 1;
    pub const BRACKET: u8 = 2;
    pub const NONE: u8 = 3;
}

/// One token of a stream sent to or received from the host; groups are an `OPEN` and a `CLOSE` token.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PmTok {
    pub tag: u8,
    /// Identifier or lifetime name (no quote), operator (one character to the host, glued from it), a literal's
    /// symbol (its text without quotes, prefix and suffix), a doc comment's text (without `///` etc.).
    pub text: String,
    /// Raw identifier or lifetime; inner doc comment.
    pub raw: bool,
    /// Block doc comment.
    pub block: bool,
    /// Literal kind (`bridge::LitKind` tag) or delimiter.
    pub kind: u8,
    /// `#`s of a raw literal.
    pub hashes: u8,
    pub suffix: Option<String>,
    pub spacing: u8,
    pub span: PmSpan,
}

/// A macro of a stub crate: its name, kind (`DERIVE`, `ATTR`, `BANG`), number in the host, helper attributes.
#[derive(Clone, Debug)]
pub struct PmDecl {
    pub name: String,
    pub kind: u8,
    pub index: u32,
    pub attrs: Vec<String>,
}

pub const DERIVE: u8 = 0;
pub const ATTR: u8 = 1;
pub const BANG: u8 = 2;

/// What the host made of one invocation.
#[derive(Debug)]
pub struct PmOut {
    /// The output stream, or the macro's panic (with its message, if it had one).
    pub tokens: Result<Vec<PmTok>, Option<String>>,
    /// `(level, message, spans)`: level 0 error, 1 warning, 2 note, 3 help.
    pub diags: Vec<(u8, String, Vec<PmSpan>)>,
}

impl Default for PmOut {
    fn default() -> Self {
        PmOut { tokens: Ok(vec![]), diags: vec![] }
    }
}

/// Where a span is, for `Span::line` and friends.
#[derive(Clone, Debug, Default)]
pub struct PmSpanInfo {
    pub file: String,
    pub local: Option<String>,
    pub line: u32,
    pub col: u32,
    pub byte_lo: u32,
    pub byte_hi: u32,
    pub text: Option<String>,
}

/// What the host asks of the compiler while a macro runs.
pub trait PmServices {
    /// `TokenStream::from_str`: `text` lexed, every token with `span` (the call site).
    fn lex(&mut self, text: &str, span: PmSpan) -> Result<Vec<PmTok>, String>;
    /// `Literal::from_str`: `(kind, hashes, symbol, suffix)`.
    fn literal(&mut self, text: &str) -> Result<(u8, u8, String, Option<String>), String>;
    fn span_info(&mut self, s: PmSpan) -> PmSpanInfo;
    /// A non-ASCII identifier, validated (`None`: not an identifier).
    fn ident(&mut self, text: &str) -> Option<String>;
    /// `Span::parent`: the invocation of the macro whose expansion made the span's context (`None` for a span of the
    /// source itself).
    fn span_parent(&mut self, s: PmSpan) -> Option<PmSpan>;
    /// `TokenStream::expand_expr`: `toks` (an expression) with its macro calls expanded, if that gives a literal
    /// (rustc: only literals succeed).
    fn expand_expr(&mut self, toks: &[PmTok]) -> Option<Vec<PmTok>>;
    /// The requests that follow are those of the invocation at `node` (`PmHost::expand_many`).
    fn set_node(&mut self, _node: u32) {}
}

/// Whether a request of the host (`PmServices`, by its tag on the pipe) changes the compiler's state: only
/// `expand_expr` (it expands macros: hygiene contexts, symbols). The others read it, in any order.
pub fn changes_state(request: u8) -> bool {
    request == 5
}

/// One invocation, prepared: the macro (its number in the host), the expansion's spans (def site, call site, mixed
/// site), an attribute macro's arguments, the input, and the node it was made for (`PmServices::set_node`).
#[derive(Clone, Debug)]
pub struct PmJob {
    pub index: u32,
    pub globals: [PmSpan; 3],
    pub attr: Option<Vec<PmTok>>,
    pub input: Vec<PmTok>,
    pub node: u32,
}

/// The running host: expands one invocation of its macro `index` (`attr`: an attribute macro's arguments).
pub trait PmHost: Send {
    fn expand(
        &mut self,
        index: u32,
        globals: [PmSpan; 3],
        attr: Option<&[PmTok]>,
        input: &[PmTok],
        cx: &mut dyn PmServices,
    ) -> Result<PmOut, String>;

    /// The invocations `jobs` (independent of each other's outputs), their outputs in the same order. A host may run
    /// them side by side; the requests that change the compiler's state (`changes_state`) are answered in invocation
    /// order (those of job `j` once every job before it has its output), the others as they come, so the compiler's
    /// state and the outputs do not depend on which ran first.
    fn expand_many(&mut self, jobs: &[PmJob], cx: &mut dyn PmServices) -> Vec<Result<PmOut, String>> {
        jobs.iter()
            .map(|j| {
                cx.set_node(j.node);
                self.expand(j.index, j.globals, j.attr.as_deref(), &j.input, cx)
            })
            .collect()
    }

    /// Whether the host is already built and ready to serve invocations without an in-process build running beside the
    /// front end (e.g. a serialized host build or a cached host binary). Must not block.
    fn is_ready(&self) -> bool {
        false
    }
}

/// The program build's proc macros: the host, and the macros of each stub crate (by its index among the libraries).
#[derive(Clone)]
pub struct PmSetup {
    pub host: std::sync::Arc<std::sync::Mutex<Box<dyn PmHost>>>,
    pub crates: Vec<(usize, Vec<PmDecl>)>,
}

impl std::fmt::Debug for PmSetup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PmSetup({} crates)", self.crates.len())
    }
}

/// The expander's proc-macro state.
pub struct ProcMacros {
    pub host: std::sync::Arc<std::sync::Mutex<Box<dyn PmHost>>>,
    /// Expander crate id of a stub crate -> its macros.
    pub crates: FxMap<u16, Vec<PmDecl>>,
    /// Inclusive crate-id bounds of stub crates (`stub_min > stub_max` when empty) for 1-compare rejection of non-stub
    /// crates (`core`/`alloc`/`std`) in `pm_decl_ref` / `pm_is`.
    pub(crate) stub_min: u16,
    pub(crate) stub_max: u16,
    /// O(1) lookup `(stub_crate_id, interned_name_sym) -> index in crates[&stub_crate_id]`.
    pub(crate) decl_idx: FxMap<(u16, u32), usize>,
    /// Symbols of the attribute macros' and the derives' names (a quick test before resolving a path).
    pub attr_names: FxSet<u32>,
    pub derive_names: FxSet<u32>,
    /// Union of interned derive-helper attribute symbols declared by all `DERIVE` proc macros (`attributes(...)`).
    pub helper_names: FxSet<u32>,
    /// Per-derive interned helper attribute symbols: `(stub_crate_id, derive_name_sym) -> helper syms`.
    pub(crate) decl_helpers: FxMap<(u16, u32), Vec<u32>>,
    /// Derive-helper attribute symbols inherited by items whose `derives_before` already expanded and were stripped
    /// ahead of an attribute macro (e.g. `#[derive(DeriveWhere)]` before `#[derive_where_visited]`).
    pub(crate) item_helpers: FxMap<u32, Vec<u32>>,
    /// Statements and expressions in bodies an attribute macro stands on, found by the scan, not expanded yet: the
    /// body rounds expand them (`calls.rs`), before anything inside them.
    pub(crate) body_targets: FxSet<u32>,
    /// Invocations sent to the host.
    pub invocations: usize,
    /// No invocation goes to the host (`Expander::pm_hold`): the rounds stop where only proc macros are left.
    pub hold: bool,
    /// Crates from this expander id on expand nothing (`Expander::pm_hold_crates`): in a world shared with the macro
    /// host, the program's crates wait while the host's crates expand and list their macros. `u16::MAX`: none.
    pub held_from: u16,
    /// Pending queues parked while `held_from != u16::MAX` (program crates waiting during host expansion) so host
    /// rounds never iterate or ancestor-walk program-crate items.
    pub(crate) held_calls: Vec<u32>,
    pub(crate) held_derives: Vec<u32>,
    pub(crate) held_attrs: Vec<u32>,
    /// Classified proc-macro derives parked across non-`pm_turn` rounds (avoiding re-running `classify_derives` on
    /// every round before the proc-macro turn).
    pub(crate) pm_derive_pending: Vec<u32>,
    /// Resolved proc-macro bang calls parked once item expansion quiesces under `hold == true`, restored on
    /// `pm_hold(false)`.
    pub(crate) pm_call_pending: Vec<u32>,
    /// Incremental cache for `pm_held_items`: avoids re-resolving held `attr_pending` items on every item round.
    pub(crate) held_cache: invoke::HeldCache,
    /// Text of output tokens added to the source (`(lo, hi)` in `Source::ext`) and their span, in order: a token
    /// keeps its span when it goes to another macro, and its place is its span's (`site_of`).
    pub ext_pos: Vec<(u32, u32, PmSpan)>,
}

impl ProcMacros {
    /// The span of the token text at `lo` in `Source::ext`, if a macro's output put it there.
    pub fn ext_span(&self, lo: u32) -> Option<PmSpan> {
        let i = self.ext_pos.partition_point(|e| e.0 <= lo).checked_sub(1)?;
        let (a, b, sp) = self.ext_pos[i];
        (a <= lo && lo < b.max(a + 1)).then_some(sp)
    }

    /// The source position of the token text at `lo` in `Source::ext`, if a macro's output put it there.
    pub fn ext_site(&self, lo: u32) -> Option<u32> {
        self.ext_span(lo).map(|s| s.lo)
    }

    fn register_decls(&mut self, stub: u16, decls: &[PmDecl], syms: &mut crate::tok::Symbols, src: &mut crate::tok::Source) {
        self.stub_min = self.stub_min.min(stub);
        self.stub_max = self.stub_max.max(stub);
        for (idx, d) in decls.iter().enumerate() {
            let s = syms.intern(src, d.name.as_bytes());
            self.decl_idx.entry((stub, s)).or_insert(idx);
            match d.kind {
                ATTR => {
                    self.attr_names.insert(s);
                }
                DERIVE => {
                    self.derive_names.insert(s);
                    if !d.attrs.is_empty() {
                        let hs = self.decl_helpers.entry((stub, s)).or_default();
                        for a in &d.attrs {
                            let h = syms.intern(src, a.as_bytes());
                            self.helper_names.insert(h);
                            if !hs.contains(&h) {
                                hs.push(h);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

impl crate::driver::Expander {
    /// The source position a token's text at `lo` stands for: `lo`, or for text a proc macro's output added, its
    /// span's position.
    pub fn site_of(&self, lo: u32) -> u32 {
        if lo < crate::tok::EXT_BASE {
            return lo;
        }
        self.pm.as_ref().and_then(|p| p.ext_site(lo)).unwrap_or(lo)
    }

    /// Turns on proc macros: `crates` are the stub crates (expander crate id) and their macros. Before `start`.
    pub fn pm_setup(
        &mut self,
        host: std::sync::Arc<std::sync::Mutex<Box<dyn PmHost>>>,
        crates: FxMap<u16, Vec<PmDecl>>,
    ) {
        let mut pm = ProcMacros {
            host,
            crates,
            stub_min: u16::MAX,
            stub_max: 0,
            decl_idx: FxMap::default(),
            attr_names: FxSet::default(),
            derive_names: FxSet::default(),
            helper_names: FxSet::default(),
            decl_helpers: FxMap::default(),
            item_helpers: FxMap::default(),
            body_targets: Default::default(),
            invocations: 0,
            hold: false,
            held_from: u16::MAX,
            held_calls: vec![],
            held_derives: vec![],
            held_attrs: vec![],
            pm_derive_pending: vec![],
            pm_call_pending: vec![],
            held_cache: Default::default(),
            ext_pos: vec![],
        };
        let mut ids: Vec<u16> = pm.crates.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let decls = pm.crates[&id].clone();
            pm.register_decls(id, &decls, &mut self.syms, &mut self.src);
        }
        self.pm = Some(Box::new(pm));
        self.bump_item_epoch();
    }

    /// Holds back everything in the crates from expander id `from` on (`None`: nothing): their macro calls, derives and
    /// attribute macros are parked off the active queues until `from` is lifted, so host rounds in a shared world pay
    /// zero per-round scan cost for program crates.
    pub fn pm_hold_crates(&mut self, from: Option<u16>) {
        if self.pm.is_none() {
            return;
        }
        // Restore any previously parked items in exact order first.
        let (hc, hd, ha) = {
            let pm = self.pm.as_mut().unwrap();
            (
                std::mem::take(&mut pm.held_calls),
                std::mem::take(&mut pm.held_derives),
                std::mem::take(&mut pm.held_attrs),
            )
        };
        if !hc.is_empty() {
            self.pending.extend(hc);
        }
        if !hd.is_empty() {
            self.derive_pending.extend(hd);
        }
        if !ha.is_empty() {
            self.attr_pending.extend(ha);
        }
        let lo = from.unwrap_or(u16::MAX);
        if lo != u16::MAX {
            let mut keep_c = Vec::new();
            let mut park_c = Vec::new();
            for n in std::mem::take(&mut self.pending) {
                if self.crate_of(n) >= lo {
                    park_c.push(n);
                } else {
                    keep_c.push(n);
                }
            }
            self.pending = keep_c;
            let mut keep_d = Vec::new();
            let mut park_d = Vec::new();
            for n in std::mem::take(&mut self.derive_pending) {
                if self.crate_of(n) >= lo {
                    park_d.push(n);
                } else {
                    keep_d.push(n);
                }
            }
            self.derive_pending = keep_d;
            let mut keep_a = Vec::new();
            let mut park_a = Vec::new();
            for n in std::mem::take(&mut self.attr_pending) {
                if self.crate_of(n) >= lo {
                    park_a.push(n);
                } else {
                    keep_a.push(n);
                }
            }
            self.attr_pending = keep_a;
            if let Some(pm) = self.pm.as_mut() {
                pm.held_cache.clear();
            }
            let pm = self.pm.as_mut().unwrap();
            pm.held_calls = park_c;
            pm.held_derives = park_d;
            pm.held_attrs = park_a;
        }
        self.pm.as_mut().unwrap().held_from = lo;
        self.bump_item_epoch();
    }

    /// Links synthesized crate-root expansions (`roots`, `ranges`, `ctxs`), parsing non-empty pieces and scanning them.
    pub(crate) fn pm_link_synth_roots(
        &mut self,
        syn: &mut dyn crate::parse::FragParser,
        label: &str,
        roots: &[u32],
        ranges: &[(usize, usize)],
        ctxs: &[u32],
    ) -> Result<(), String> {
        use crate::arena::NONE as NO_NODE;
        use crate::driver::{Exp, Piece, SyntaxError};
        let first_exp = self.expansions.len();
        self.expansions.reserve(roots.len());
        self.exp_of.reserve(roots.len());
        let mut parse_starts: Vec<u32> = Vec::with_capacity(roots.len());
        let mut parse_map: Vec<usize> = Vec::with_capacity(roots.len());
        for (j, &(lo, hi)) in ranges.iter().enumerate() {
            let root = roots[j];
            let idx = self.expansions.len() as u32;
            self.expansions.push(Exp {
                node: root,
                macro_id: NO_NODE,
                lo: lo as u32,
                hi: hi as u32,
                root: NO_NODE,
                arm: 0,
                ctx_base: ctxs[j],
                args: (0, 0),
            });
            self.insert_exp_of(root, idx);
            if lo < hi {
                parse_starts.push(lo as u32);
                parse_map.push(j);
            }
        }
        if parse_starts.is_empty() {
            return Ok(());
        }
        let (batch_lo, batch_hi) = (ranges[0].0, ranges.last().unwrap().1);
        let parsed = syn.parse_items(&self.toks, batch_lo, batch_hi, &parse_starts)?;
        for e in &parsed.errors {
            let token = e.token + batch_lo as u32;
            self.syntax_errors.push(SyntaxError { token, call: NO_NODE, message: format!("{label}: {}", e.message) });
        }
        let (base, parsed_roots) = self.append_parsed_roots(parsed.arena.seg(), batch_lo as u32, NO_NODE);
        let mut piece = Piece::default();
        for r in parsed_roots {
            let j = parse_map[piece.of(&parse_starts, self.arena.tok_lo[r as usize])];
            self.arena.parent[r as usize] = roots[j];
            if self.expansions[first_exp + j].root == NO_NODE {
                self.expansions[first_exp + j].root = r;
            }
        }
        self.kill_scan(vec![(base, self.arena.len())]);
        Ok(())
    }

    /// Gives the stub crates their macros once the host's crates have listed them (`expand_proc_macro_decls`, in a world
    /// shared with the host): each stub root gets one `#[macro_export] macro_rules!` per macro as an expansion of the
    /// root (the splice puts its items after the root's, as for the test harness), then `scan` (node ranges of the
    /// crates that may use them: the program's files) is scanned again for attribute macros, whose names were not known
    /// when those files were first scanned. A stub crate's root is loaded with a placeholder item only.
    pub fn pm_fill(
        &mut self,
        syn: &mut dyn crate::parse::FragParser,
        stubs: Vec<(u16, Vec<PmDecl>)>,
        scan: &[(usize, usize)],
    ) -> Result<(), String> {
        if self.pm.is_none() {
            return Err("proc macros: no host set up".into());
        }
        let mut roots: Vec<u32> = Vec::with_capacity(stubs.len());
        let mut texts: Vec<String> = Vec::with_capacity(stubs.len());
        for (stub, decls) in stubs {
            let root = self.crates.get(stub as usize).ok_or("proc macros: stub crate not loaded")?.root;
            if self.exp_of.contains_key(&root) || roots.contains(&root) {
                return Err("proc macros: a stub crate's root was expanded already".into());
            }
            let text = stub_text(&decls);
            let pm = self.pm.as_mut().unwrap();
            pm.register_decls(stub, &decls, &mut self.syms, &mut self.src);
            pm.crates.insert(stub, decls);
            roots.push(root);
            texts.push(text);
        }
        if !roots.is_empty() {
            let text_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
            let ctxs = vec![0u32; texts.len()];
            let ranges = self.add_synth_batch(&text_refs, &ctxs)?;
            self.pm_link_synth_roots(syn, "proc-macro stub", &roots, &ranges, &ctxs)?;
        }
        self.attr_uses_rev = self.with_renames_read(|r| r.rev);
        self.attr_scan(scan);
        self.bump_item_epoch();
        Ok(())
    }

    /// Invokes `f(lo, hi)` for each effective attribute content of `ATTR` node `attr` (expanding `#[cfg_attr]` only
    /// when the head is `cfg_attr`, avoiding `crate_of` walks and `Vec` allocations on ordinary attributes).
    #[inline]
    pub(crate) fn for_each_attr_effective(&self, attr: usize, mut f: impl FnMut(usize, usize)) {
        let (lo, hi) = self.attr_content(attr);
        if lo < hi
            && self.toks.kind[lo] == crate::tok::kind::IDENT
            && self.toks.aux[lo] == self.names.cfg_attr
            && lo + 1 < hi
        {
            let cr = self.crate_of(attr as u32) as usize;
            let cx = crate::cfg::CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
            let mut out = vec![];
            self.push_attr(&cx, cr, lo, hi, &mut out);
            for (x, y) in out {
                f(x, y);
            }
        } else {
            f(lo, hi);
        }
    }

    /// The effective attributes of the attribute node `attr` (a `cfg_attr` gives what it holds when its predicate
    /// holds), as token ranges of their contents.
    pub(crate) fn attr_effective(&self, attr: usize) -> Vec<(usize, usize)> {
        let (lo, hi) = self.attr_content(attr);
        if lo < hi
            && self.toks.kind[lo] == crate::tok::kind::IDENT
            && self.toks.aux[lo] == self.names.cfg_attr
            && lo + 1 < hi
        {
            let cr = self.crate_of(attr as u32) as usize;
            let cx = crate::cfg::CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
            let mut out = vec![];
            self.push_attr(&cx, cr, lo, hi, &mut out);
            out
        } else {
            vec![(lo, hi)]
        }
    }
}

/// Hygiene contexts a proc-macro expansion takes (its mixed-site and def-site marks): the body rounds predict them.
pub const CTXS: u32 = 2;

/// The items of a stub crate: one exported `macro_rules!` per macro, so `extern crate`, `use pm::Derive`,
/// `#[macro_use]` and paths find them as other macros (a call resolved to one goes to the host).
pub fn stub_text(decls: &[PmDecl]) -> String {
    let mut s = String::from("// The macros of a proc-macro crate, expanded by the macro host (concorde).\n");
    for d in decls {
        s.push_str(&format!("#[macro_export] macro_rules! {} {{ ($($t:tt)*) => {{}} }}\n", d.name));
    }
    s
}
