//! Every body, parsed and macro-expanded in the front, ahead of resolve: the bodies of all fns, consts and statics
//! the crates define (also those of items declared inside bodies, which appear as their enclosing bodies are parsed),
//! so the splice can put them into the resolver's arena and items inside bodies get DefIds.

use crate::early::Early;
use crate::run::ms;
use crate::upload::Dst;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::{BodyStats, Expander};
use concorde_expand::syntax_glue::Syn;

/// Rounds of nested bodies: a fn declared inside a body declares its own body, and so on.
const MAX_NESTING: usize = 32;

/// The body leaves (`FN_BODY`, `CONST_INIT` of a fn, const or static; a delegation's target block) that are not parsed
/// as bodies yet, in arena order: live (no dead node up the ancestor chain) and part of a crate (the chain ends at a
/// crate root, not at a file no `mod` declaration linked). A leaf that already has children (an initializer the header parser parsed in place,
/// a body a macro's output came with) is parsed again as a body like the others, as body preparation always did: its
/// macros are expanded and the splice emits the body in place of those children.
pub fn unparsed_leaves(ex: &Expander, from: usize) -> Vec<u32> {
    unparsed_leaves_but(ex, from, &[], None, None)
}

/// `unparsed_leaves` but those of the crates `skip` marks (by expander crate id), skipping nodes `< before` in crates
/// already processed in the pre-proc-macro body pass (`done_before`), and optionally filtering out pure-expression,
/// macro-free, item-free, `#[cfg]`-free `FN_BODY` leaves of crates marked in `lazy`.
pub(crate) fn unparsed_leaves_but(
    ex: &Expander,
    from: usize,
    skip: &[bool],
    done_before: Option<(usize, &[bool])>,
    lazy: Option<&LazyFilter<'_>>,
) -> Vec<u32> {
    let n = ex.arena.len().max(from);
    let chunks = (n - from).div_ceil(LEAF_CHUNK);
    if chunks < 2 {
        return leaves_in(ex, skip, done_before, lazy, from, n);
    }
    let mut found: Vec<Vec<u32>> = vec![vec![]; chunks];
    let slot_ptr = Dst(found.as_mut_ptr());
    ex.pool.for_each_claimed(chunks, 2, |c| {
        let lo = from + c * LEAF_CHUNK;
        let v = leaves_in(ex, skip, done_before, lazy, lo, (lo + LEAF_CHUNK).min(n));
        // SAFETY: chunk `c` is claimed once and exclusively owns `found[c]`.
        unsafe { slot_ptr.write(c, v) };
    });
    let total: usize = found.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for v in found {
        out.extend(v);
    }
    out
}

/// Whether the tokens of leaf `i` hold `macro_rules!`.
fn declares_macro(ex: &Expander, i: usize) -> bool {
    let (lo, hi) = (ex.arena.tok_lo[i] as usize, (ex.arena.tok_hi[i] as usize).min(ex.toks.len()));
    let end = hi.saturating_sub(1);
    if lo >= end {
        return false;
    }
    let t = &ex.toks;
    for (off, &aux) in t.aux[lo..end].iter().enumerate() {
        if aux == concorde_lex::sym::MACRO_RULES {
            let j = lo + off;
            if t.kind[j] == concorde_expand::tok::kind::IDENT
                && t.kind[j + 1] == concorde_expand::tok::kind::PUNCT
                && t.aux[j + 1] == b'!' as u32
            {
                return true;
            }
        }
    }
    false
}

/// Nodes per unit of work of `unparsed_leaves`.
const LEAF_CHUNK: usize = 1 << 13;

/// Whether any of the 16 `head` words at `heads[off..off + 16]` has AST kind in `FN_BODY..=CONST_ARG` (`90..=94`).
#[inline(always)]
fn has_body_leaf_16(heads: &[u32], off: usize, neon: bool) -> bool {
    const _: () = assert!(
        k::FN_BODY == 90
            && concorde_syntax::ast::CONST_INIT == 91
            && concorde_syntax::ast::ARRAY_LEN == 92
            && concorde_syntax::ast::CONST_ARG == 94
    );
    #[cfg(target_arch = "aarch64")]
    if neon {
        use std::arch::aarch64::*;
        // SAFETY: caller ensures `off + 16 <= heads.len()` and NEON is verified.
        unsafe {
            let p = heads.as_ptr().add(off);
            let v_lo16 = vdupq_n_u32(0xFFFF);
            let v_base = vdupq_n_u32(k::FN_BODY as u32);
            let v_span = vdupq_n_u32((concorde_syntax::ast::CONST_ARG - k::FN_BODY) as u32);
            let m0 = vcleq_u32(vsubq_u32(vandq_u32(vld1q_u32(p), v_lo16), v_base), v_span);
            let m1 = vcleq_u32(vsubq_u32(vandq_u32(vld1q_u32(p.add(4)), v_lo16), v_base), v_span);
            let m2 = vcleq_u32(vsubq_u32(vandq_u32(vld1q_u32(p.add(8)), v_lo16), v_base), v_span);
            let m3 = vcleq_u32(vsubq_u32(vandq_u32(vld1q_u32(p.add(12)), v_lo16), v_base), v_span);
            return vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = neon;
    let mut any = false;
    for &h in &heads[off..off + 16] {
        any |= ((h & 0xFFFF) as u16).wrapping_sub(k::FN_BODY) <= (concorde_syntax::ast::CONST_ARG - k::FN_BODY);
    }
    any
}

/// `unparsed_leaves` among the nodes `lo..hi`.
fn leaves_in(
    ex: &Expander,
    skip: &[bool],
    done_before: Option<(usize, &[bool])>,
    lazy: Option<&LazyFilter<'_>>,
    lo: usize,
    hi: usize,
) -> Vec<u32> {
    let a = &ex.arena;
    let has_body_roots = !ex.body_root.is_empty();
    let root_crate = |r: u32| -> Option<u16> {
        let c = ex.root_crate_of(r)?;
        if !skip.is_empty() && skip.get(c as usize).copied().unwrap_or(false) {
            return None;
        }
        Some(c)
    };
    let mut out = vec![];
    // Contiguous methods/consts inside an `impl` or `mod` share the same ancestor `p = a.parent[owner]`; cache its
    // liveness + root crate + whether it sits inside a body/block to avoid repeating the ancestor walk.
    let mut cached_p = NONE;
    let mut cached_cr: Option<(u16, bool)> = None;
    let heads = &a.head[lo..hi];
    let len = heads.len();
    let neon = concorde_cpu::Capabilities::global().has_neon();
    let mut off = 0usize;
    while off < len {
        // 16-lane NEON pre-filter skips >98% of non-leaf blocks at memory bandwidth before inspecting per-node kinds.
        while off + 16 <= len && !has_body_leaf_16(heads, off, neon) {
            off += 16;
        }
        if off >= len {
            break;
        }
        let end = (off + 16).min(len);
        while off < end {
            let h = heads[off];
            let kd = (h & 0xFFFF) as u16;
            let i = lo + off;
            off += 1;
            // An array length, discriminant or const argument of a header that declares a macro (`[u8; { macro_rules!
            // m { .. } m!() }]`): its macros are visible to the bodies (a `#[macro_export]` one in the whole crate), so it
            // is parsed with them; the others wait for the checker (`prepare_sig_consts`).
            let anon = match kd {
                k::FN_BODY | concorde_syntax::ast::CONST_INIT => false,
                concorde_syntax::ast::ARRAY_LEN..=concorde_syntax::ast::CONST_ARG => {
                    if !declares_macro(ex, i) {
                        continue;
                    }
                    true
                }
                _ => continue,
            };
            if has_body_roots && ex.body_root.contains_key(&(i as u32)) {
                continue;
            }
            let owner = a.parent[i];
            // A delegation's target block (`reuse path { target }`) and `#![feature(default_field_values)]` field default
            // initializers (`field: Ty = expr`) are bodies too (`splice/deleg.rs`, `concorde-check`).
            let ok = |kd: u16| matches!(kd, k::FN | k::CONST | k::STATIC | k::FIELD) || kd == concorde_syntax::ast::REUSE;
            if owner == NONE || !(anon || ok(a.kind(owner as usize))) {
                continue;
            }
            if ex.dead[i] != 0 || ex.dead[owner as usize] != 0 {
                continue;
            }
            let p = a.parent[owner as usize];
            let live_cr = if p == NONE {
                root_crate(owner).map(|c| (c, false))
            } else if p == cached_p {
                cached_cr
            } else {
                // Up to the root: no dead node, and a crate root at the end. Bounded by the arena size (parent links of a
                // valid arena form a forest). Also note whether any ancestor is a body/block so inner items stay eager
                // (their paths depend on their enclosing block's local items).
                let (mut n, mut live, mut in_body, mut steps) = (p, true, false, 0usize);
                while a.parent[n as usize] != NONE && steps <= a.len() {
                    if ex.dead[n as usize] != 0 {
                        live = false;
                        break;
                    }
                    let ak = a.kind(n as usize);
                    if matches!(
                        ak,
                        k::FN_BODY
                            | k::E_BLOCK
                            | concorde_syntax::ast::CONST_INIT..=concorde_syntax::ast::CONST_ARG
                    ) {
                        in_body = true;
                    }
                    n = a.parent[n as usize];
                    steps += 1;
                }
                let res = if live && ex.dead[n as usize] == 0 { root_crate(n).map(|c| (c, in_body)) } else { None };
                cached_p = p;
                cached_cr = res;
                res
            };
            if let Some((cr, in_body)) = live_cr {
                if let Some((before, done)) = done_before
                    && i < before
                    && done.get(cr as usize).copied().unwrap_or(false)
                {
                    continue;
                }
                if let Some(lf) = lazy
                    && lf.is_lazy_crate(cr)
                {
                    if in_body {
                        lf.bump(&lf.c_in_body);
                    } else if !lf.needs_eager(ex, i as u32) {
                        lf.bump(&lf.c_skipped);
                        continue;
                    }
                }
                out.push(i as u32);
            }
        }
    }
    out
}

/// Rounds with at least this many staged tokens are parsed on the GPU (`gpu`); smaller ones on the CPU, where a
/// round of a thousand nested bodies (~30k tokens) takes less than the GPU call's fixed costs. Both give the same
/// arena (the CPU parser is the GPU parser's twin).
pub(crate) const GPU_MIN_TOKENS: usize = 1 << 16;

/// The GPU body parser: the context and the parser (`concorde_syntax::frags`).
pub type Gpu<'a> = (&'a concorde_gpu::MetalContext, &'a concorde_syntax::parse::Parser);

/// Parses the bodies `leaves` and expands their macro calls (`Expander::expand_bodies`), with the bodies themselves
/// parsed in one GPU call when there are enough of them: the parser's buffers are allocated and made resident while
/// the expander writes the tokens (`Parser::frag_scratch`). With `early`, the pieces it parsed already are taken
/// from it and the others parsed now (`early.rs`).
fn expand_round(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    leaves: &[u32],
    early: Option<Early>,
    room: Option<(usize, usize)>,
    on_gpu_idle: &mut dyn FnMut() -> Result<(), String>,
) -> Result<BodyStats, String> {
    let first_seg = ex.arena.len();
    let t = std::time::Instant::now();
    let span = concorde_cpu::trace::span("bodies: plan + stage");
    // The staged tokens and the parsed nodes are written by many threads at once into the expander's columns, whose
    // first-touch page faults serialize on one mapping (stage write and assemble: about 6k faults on the std graph):
    // their pages are faulted in on threads of their own while staging plans and the bodies parse.
    let (mut toks_room, nodes_room) = match room {
        // Plain bodies stay zero-copy in place; only deferred template/derive bodies append to `ex.toks`.
        Some((t, n)) => (Some(crate::adapt::room(ex, t / 4, 0)), Some(crate::adapt::room(ex, 0, n))),
        None => (None, None),
    };
    let mut part = ex.stage_pieces(leaves, &mut || {
        if let Some(r) = toks_room.take() {
            r.join();
        }
    })?;
    // Generate derived-body texts on `ex.pool` first (fast ~1 ms) so `lex_derived_texts` (which runs on its own
    // `CpuLexer` pool with zero `ex.pool` lock usage) overlaps cleanly with `plan_deferred_bodies` + `Deferred::start`
    // instead of blocking on `ex.pool`'s job lock behind them.
    ex.syms.prepare(&ex.src);
    let dtexts = ex.derived_texts(&part)?;
    let run_deferred = |exr: &Expander, partr: &concorde_expand::driver::StagePart| -> Result<_, String> {
        let plans = exr.plan_deferred_bodies(partr)?;
        let deferred = match (&early, gpu) {
            (Some(e), Some(g)) => crate::deferred::Deferred::start(exr, g, &partr.deferred_with(&plans), e.done_buf())?,
            _ => None,
        };
        Ok((plans, deferred))
    };
    let (plans, deferred, lexed) = if dtexts.is_empty() {
        let (plans, deferred) = run_deferred(ex, &part)?;
        (plans, deferred, ex.lex_derived_texts(dtexts)?)
    } else {
        let (side, lexed) = std::thread::scope(|s| {
            let exr = &*ex;
            let lex = s.spawn(move || exr.lex_derived_texts(dtexts));
            (run_deferred(exr, &part), lex.join())
        });
        let (plans, deferred) = side?;
        let lexed = lexed.map_err(|_| "the derived bodies' thread panicked".to_string())??;
        (plans, deferred, lexed)
    };
    part.set_plans(plans);
    let plan = ex.plan_stage_rest_lexed(part, lexed)?;
    if let Some(r) = toks_room {
        r.join();
    }
    // The macro calls' outputs follow the staged tokens (about a third of the staged room on the std graph): their
    // pages are faulted in on a thread of its own while the bodies parse, since the outputs of a macro round are
    // written by all threads at once (nothing appends tokens before the macro rounds).
    let outs_room = |ex: &mut Expander| room.map(|(t, _)| crate::adapt::room(ex, t / 3, 0));
    if let (Some(early), Some(gpu)) = (early, gpu) {
        let copies = plan.copies();
        let (st, ranges) = ex.write_stage_deferred_only(plan);
        let outs = outs_room(ex);
        drop(span);
        let mut bs = BodyStats { bodies: st.order.len(), stage_ms: ms(t), ..Default::default() };
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("bodies: parse (early batch + late pieces)");
        let (base, first_roots, errors, es) =
            early.parse_staged(ex, syn, gpu, &st, &ranges, &copies, nodes_room, deferred)?;
        drop(ranges);
        drop(copies);
        drop(span);
        bs.parse_ms = ms(t);
        if concorde_cpu::trace::front("") {
            eprintln!("[front] early batch: {es:?}");
        }
        // The body parse GPU bursts are done and `link + expand_in_bodies` is CPU-only: fire `on_gpu_idle` now so
        // `make_resident` wires the spliced arena + token buffers during the ~14 ms idle GPU window.
        on_gpu_idle()?;
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("bodies: link");
        ex.link_bodies_fast(&st, base, &errors, &first_roots);
        drop((st, first_roots, errors));
        bs.attach_ms = ms(t);
        drop(span);
        let _span = concorde_cpu::trace::span("bodies: expand macro calls");
        if let Some(r) = outs {
            r.join();
        }
        return ex.expand_in_bodies(first_seg, syn, bs);
    }
    let (st, ranges) = ex.write_stage_deferred_only(plan);
    let outs = outs_room(ex);
    drop(span);
    let n = st.order.len();
    let mut bs = BodyStats { bodies: n, stage_ms: ms(t), ..Default::default() };
    if n > 0 {
        let (base, first_roots, errors, parse_ms, assemble_ms) =
            crate::early::parse_ranges(ex, syn, gpu, &st, &ranges, nodes_room, on_gpu_idle)?;
        drop(ranges);
        bs.parse_ms = parse_ms;
        let t = std::time::Instant::now();
        ex.link_bodies_fast(&st, base, &errors, &first_roots);
        drop((st, first_roots, errors));
        bs.attach_ms = assemble_ms + ms(t);
    } else if let Some(r) = nodes_room {
        drop((st, ranges));
        r.join();
    } else {
        drop((st, ranges));
    }
    let _span = concorde_cpu::trace::span("bodies: expand macro calls");
    if let Some(r) = outs {
        r.join();
    }
    ex.expand_in_bodies(first_seg, syn, bs)
}

/// Parses and expands every body; returns the totals of all rounds. With `gpu`, big rounds parse on the GPU; `early`
/// is the batch `Early::start` committed before the items expanded, used by the first round. `room`: how many tokens
/// and nodes the first round's staging and parse add (about 0.46x the loaded tokens and 1.7x the loaded nodes on the
/// std graph), whose pages are faulted in ahead of them.
pub fn expand_all(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    early: Option<Early>,
    room: Option<(usize, usize)>,
) -> Result<BodyStats, String> {
    expand_all_but(ex, syn, gpu, early, room, &[])
}

/// `expand_all` but the bodies of the crates `skip` marks (by expander crate id), which a later call does: a program's
/// front parses and expands every body that cannot depend on its proc macros' outputs while its macro host is still
/// being built (`run_with`).
pub fn expand_all_but(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    early: Option<Early>,
    room: Option<(usize, usize)>,
    skip: &[bool],
) -> Result<BodyStats, String> {
    expand_all_with_hook(ex, syn, gpu, early, room, 0, skip, None, &[], &mut || Ok(()))
}

/// `expand_all_but` with an `on_gpu_idle` callback invoked right after each body round's GPU parse completes (before
/// CPU linking & body macro expansion), allowing the caller to submit buffer residency on the idle GPU window, a
/// `start_from` arena offset skipping prefix nodes already expanded in a `FrontSnapshot`, an optional `done_before`
/// `(arena_len, crate_mask)` skipping leaves already handled before proc macros ran, and an optional `lazy_crates`
/// mask skipping pure, macro-free, `#[cfg]`-free, item-free `FN_BODY` leaves of those crates.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand_all_with_hook(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    early: Option<Early>,
    room: Option<(usize, usize)>,
    start_from: usize,
    skip: &[bool],
    done_before: Option<(usize, &[bool])>,
    lazy_crates: &[bool],
    on_gpu_idle: &mut dyn FnMut() -> Result<(), String>,
) -> Result<BodyStats, String> {
    let (mut early, mut room) = (early, room);
    let mut total = BodyStats::default();
    let mut from = start_from;
    let mut lazy_filter = lazy_crates.iter().any(|&b| b).then(|| LazyFilter::new(ex, lazy_crates));
    for round in 0..MAX_NESTING {
        let span = concorde_cpu::trace::span("bodies: find leaves");
        // Only lazify top-level items in round 0; nested items discovered inside bodies (round >= 1) depend on their
        // enclosing block's local items and must stay eager.
        let leaves = unparsed_leaves_but(
            ex,
            from,
            skip,
            if round == 0 { done_before } else { None },
            if round == 0 { lazy_filter.as_ref() } else { None },
        );
        if round == 0
            && let Some(lf) = lazy_filter.take()
        {
            lf.report();
        }
        drop(span);
        if leaves.is_empty() {
            break;
        }
        // Leaves found later can only sit in what this round appends.
        from = ex.arena.len();
        let t = std::time::Instant::now();
        let st = expand_round(ex, syn, gpu, &leaves, early.take(), room.take(), on_gpu_idle)?;
        if concorde_cpu::trace::front("") {
            eprintln!(
                "[front] body round: {} leaves, {} parsed, {} macro calls, {:.1} ms ({})",
                leaves.len(),
                st.bodies,
                st.invocations,
                ms(t),
                st.times()
            );
        }
        total.add(&st);
    }
    Ok(total)
}

/// Sound, conservative token-level filter for `Options::lazy_std_bodies`: identifies `FN_BODY` leaves in lazy crates
/// that are guaranteed pure-expression, macro-free, `#[cfg]`-free, item-free, and `use`-free, so `concorde-front` can
/// skip eagerly parsing, expanding, and splicing them while `Expander::parse_lazy_body_ro` parses them lock-free on
/// demand if reachable.
pub(crate) struct LazyFilter<'a> {
    lazy_crates: &'a [bool],
    has_custom_attrs: bool,
    eager_bloom: u64,
    eager_syms: [u32; 20],
    eager_len: usize,
    safe_attr_bloom: u64,
    safe_attr_syms: [u32; 32],
    safe_attr_len: usize,
    /// Lock-free memo of `DeferKind::Rules` template eagerness indexed by `pc` in `ex.prog.code`:
    /// `0` = uncomputed, `1` = lazy (atomic-only vars), `2` = check `e.args`, `3` = eager.
    tmpl_state: Vec<std::sync::atomic::AtomicU8>,
    /// Lock-free memo of `tokens_need_eager(ex, e.args.0, e.args.1, false)` indexed by `dr.exp`:
    /// `0` = uncomputed, `1` = lazy, `2` = eager.
    exp_args_state: Vec<std::sync::atomic::AtomicU8>,
    trace: bool,
    c_skipped: std::sync::atomic::AtomicUsize,
    c_in_body: std::sync::atomic::AtomicUsize,
    c_const_other: std::sync::atomic::AtomicUsize,
    c_derive: std::sync::atomic::AtomicUsize,
    c_rules_eager: std::sync::atomic::AtomicUsize,
    c_plain_eager: std::sync::atomic::AtomicUsize,
}

const fn eager_kw_mask() -> [u64; 3] {
    use concorde_lex::sym;
    // Unconditional item / `use` / macro keywords (`fn`, `extern`, `const`, and contextual `union` are checked
    // separately so fn-pointer types `fn(...)`/`extern "C" fn(...)`, `*const T`/`const {}`, and `.union(...)` stay lazy).
    const KWS: &[u32] = &[
        sym::KW_IMPL,
        sym::KW_TRAIT,
        sym::KW_MOD,
        sym::KW_STATIC,
        sym::KW_STRUCT,
        sym::KW_ENUM,
        sym::KW_TYPE,
        sym::KW_USE,
        sym::KW_MACRO,
        sym::MACRO_RULES,
    ];
    let mut m = [0u64; 3];
    let mut i = 0;
    while i < KWS.len() {
        let s = KWS[i] as usize;
        assert!(s < 192);
        m[s >> 6] |= 1u64 << (s & 63);
        i += 1;
    }
    m
}

impl<'a> LazyFilter<'a> {
    fn new(ex: &mut Expander, lazy_crates: &'a [bool]) -> Self {
        let mut eager_syms = [0u32; 20];
        let mut eager_len = 0usize;
        let mut eager_bloom = 0u64;
        for name in [
            b"cfg".as_slice(),
            b"cfg_attr",
            b"rustc_inherit_overflow_checks",
            b"track_caller",
            b"no_mangle",
            b"export_name",
            b"used",
            b"lang",
            b"link_section",
            b"rustc_std_internal_symbol",
            b"global_allocator",
            b"alloc_error_handler",
            b"panic_handler",
            b"linkage",
            b"macro_export",
            b"global_asm",
            b"naked_asm",
            b"include",
        ] {
            if let Some(id) = ex.syms.find(&ex.src, name) {
                eager_bloom |= 1u64 << (id & 63);
                if !eager_syms[..eager_len].contains(&id) {
                    eager_syms[eager_len] = id;
                    eager_len += 1;
                }
            }
        }
        let has_custom_attrs = ex.has_custom_attr_macros();
        let mut safe_attr_syms = [0u32; 32];
        let mut safe_attr_len = 0usize;
        let mut safe_attr_bloom = 0u64;
        if has_custom_attrs {
            for name in [
                b"allow".as_slice(),
                b"warn",
                b"deny",
                b"forbid",
                b"expect",
                b"doc",
                b"inline",
                b"cold",
                b"must_use",
                b"deprecated",
                b"automatically_derived",
                b"clippy",
                b"rustfmt",
                b"repr",
                b"target_feature",
                b"optimize",
                b"coverage",
                b"miri",
                b"kani",
                b"diagnostic",
                b"unsafe",
                b"default",
                b"non_exhaustive",
                b"should_panic",
                b"ignore",
                b"test",
                b"bench",
                b"allow_internal_unstable",
                b"allow_internal_unsafe",
                b"unstable",
                b"stable",
            ] {
                if let Some(id) = ex.syms.find(&ex.src, name) {
                    safe_attr_bloom |= 1u64 << (id & 63);
                    if safe_attr_len < safe_attr_syms.len() && !safe_attr_syms[..safe_attr_len].contains(&id) {
                        safe_attr_syms[safe_attr_len] = id;
                        safe_attr_len += 1;
                    }
                }
            }
        }
        let (tmpl_state, exp_args_state) = if ex.deferred.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            (
                (0..ex.prog.code.len()).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
                (0..ex.expansions.len()).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
            )
        };
        Self {
            lazy_crates,
            has_custom_attrs,
            eager_bloom,
            eager_syms,
            eager_len,
            safe_attr_bloom,
            safe_attr_syms,
            safe_attr_len,
            tmpl_state,
            exp_args_state,
            trace: concorde_cpu::trace::front(""),
            c_skipped: Default::default(),
            c_in_body: Default::default(),
            c_const_other: Default::default(),
            c_derive: Default::default(),
            c_rules_eager: Default::default(),
            c_plain_eager: Default::default(),
        }
    }

    fn report(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.trace {
            eprintln!(
                "[front] lazy filter: skipped={} | eager: const_other={} derive={} rules={} plain={} in_body={}",
                self.c_skipped.load(Relaxed),
                self.c_const_other.load(Relaxed),
                self.c_derive.load(Relaxed),
                self.c_rules_eager.load(Relaxed),
                self.c_plain_eager.load(Relaxed),
                self.c_in_body.load(Relaxed),
            );
        }
    }

    #[inline]
    fn bump(&self, c: &std::sync::atomic::AtomicUsize) {
        if self.trace {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline]
    fn is_lazy_crate(&self, c: u16) -> bool {
        self.lazy_crates.get(c as usize).copied().unwrap_or(false)
    }

    /// Returns `true` if token range `lo..hi` may contain any inner item, `use`, semantic attribute (`cfg`,
    /// `cfg_attr`, `rustc_inherit_overflow_checks`, `track_caller`, linker/lang attrs), or macro invocation
    /// `IDENT ! ( / [ / {`.
    ///
    /// When `scoped_attrs` is `true` (standalone `FN_BODY` / `CONST_INIT`), `eager_syms` are only matched inside
    /// `#[...]` / `#![...]` attribute brackets so ordinary locals/fields/methods named `used`, `cfg`, `lang`, etc.
    /// stay lazy; when `false` (`DeferKind::Rules` template chunks/args where `#[$meta]` can split across `T_COPY`
    /// and `T_VAR`), `eager_syms` match anywhere.
    fn tokens_need_eager(&self, ex: &Expander, lo: usize, hi: usize, scoped_attrs: bool) -> bool {
        use concorde_expand::tok::{F_JOINT, F_RAW, kind};
        use concorde_lex::sym;
        const EAGER_KW: [u64; 3] = eager_kw_mask();
        let t = &ex.toks;
        let hi = hi.min(t.len());
        let kinds = &t.kind;
        let auxs = &t.aux;
        let flags = &t.flags;
        let eager_syms = &self.eager_syms[..self.eager_len];
        let safe_attr_syms = &self.safe_attr_syms[..self.safe_attr_len];
        let mut attr_depth = 0usize;
        let mut attr_open_at = usize::MAX;
        let mut attr_head = false;
        for j in lo..hi {
            let kd = kinds[j];
            if scoped_attrs {
                if kd == kind::PUNCT && auxs[j] == b'#' as u32 && attr_depth == 0 {
                    if j + 1 < hi && kinds[j + 1] == kind::OPEN_BRACKET {
                        attr_open_at = j + 1;
                    } else if j + 2 < hi
                        && kinds[j + 1] == kind::PUNCT
                        && auxs[j + 1] == b'!' as u32
                        && kinds[j + 2] == kind::OPEN_BRACKET
                    {
                        attr_open_at = j + 2;
                    }
                    continue;
                } else if kd == kind::OPEN_BRACKET {
                    if attr_depth > 0 {
                        attr_depth += 1;
                    } else if j == attr_open_at {
                        attr_depth = 1;
                        attr_head = true;
                    }
                    continue;
                } else if kd == kind::CLOSE_BRACKET {
                    attr_depth = attr_depth.saturating_sub(1);
                    if attr_depth == 0 {
                        attr_head = false;
                    }
                    continue;
                }
            }
            if kd != kind::IDENT {
                if attr_head && !(kd == kind::PUNCT && auxs[j] == b':' as u32) {
                    attr_head = false;
                }
                continue;
            }
            let s = auxs[j];
            if attr_head {
                attr_head = false;
                if self.has_custom_attrs
                    && !((self.safe_attr_bloom & (1u64 << (s & 63))) != 0 && safe_attr_syms.contains(&s))
                    && !ex.syms.text(&ex.src, s).starts_with(b"rustc_")
                {
                    return true;
                }
            }
            let is_raw = (flags[j] & F_RAW) != 0;
            if !is_raw {
                if s < 192 && (EAGER_KW[(s >> 6) as usize] & (1u64 << (s & 63))) != 0 {
                    return true;
                }
                match s {
                    // Inner `fn name(...)`, skipping function pointer types `fn(...)`.
                    sym::KW_FN if !(j + 1 < hi && kinds[j + 1] == kind::OPEN_PAREN) => return true,
                    // `extern { ... }`, `extern crate`, `extern "ABI" fn name`, skipping fn-ptr types `extern ["ABI"] fn(...)`.
                    sym::KW_EXTERN => {
                        let is_fn_ptr = (j + 2 < hi
                            && kinds[j + 1] == kind::IDENT
                            && (flags[j + 1] & F_RAW) == 0
                            && auxs[j + 1] == sym::KW_FN
                            && kinds[j + 2] == kind::OPEN_PAREN)
                            || (j + 3 < hi
                                && matches!(kinds[j + 1], kind::LIT_STR | kind::LIT_RAW_STR)
                                && kinds[j + 2] == kind::IDENT
                                && (flags[j + 2] & F_RAW) == 0
                                && auxs[j + 2] == sym::KW_FN
                                && kinds[j + 3] == kind::OPEN_PAREN);
                        if !is_fn_ptr {
                            return true;
                        }
                    }
                    // Local `const NAME: T = ...` or `const _: T = ...` (skip `*const T` and `const { ... }`).
                    sym::KW_CONST
                        if !(j > lo && kinds[j - 1] == kind::PUNCT && auxs[j - 1] == b'*' as u32)
                            && j + 1 < hi
                            && kinds[j + 1] == kind::IDENT =>
                    {
                        return true;
                    }
                    // Contextual `union Name { ... }` item (skip `.union(...)`, `::union`, `let union = ...`).
                    sym::UNION
                        if j + 1 < hi
                            && kinds[j + 1] == kind::IDENT
                            && !(j > lo
                                && kinds[j - 1] == kind::PUNCT
                                && (auxs[j - 1] == b'.' as u32 || auxs[j - 1] == b':' as u32)) =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
            if (!scoped_attrs || attr_depth > 0)
                && (self.eager_bloom & (1u64 << (s & 63))) != 0
                && eager_syms.contains(&s)
            {
                return true;
            }
            // Any macro invocation `ident ! ( / [ / {`: check the rare `!` punctuation first so ~99.5% of idents
            // skip the 8-keyword prefix exclusion check.
            if j + 2 < hi
                && kinds[j + 1] == kind::PUNCT
                && auxs[j + 1] == b'!' as u32
                && (flags[j + 1] & F_JOINT) == 0
                && kind::is_open(kinds[j + 2])
                && (is_raw
                    || !matches!(
                        s,
                        sym::KW_IF
                            | sym::KW_WHILE
                            | sym::KW_RETURN
                            | sym::KW_MATCH
                            | sym::KW_BREAK
                            | sym::KW_ELSE
                            | sym::KW_IN
                            | sym::KW_MOVE
                    ))
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` if leaf `leaf` must be eagerly parsed in `concorde-front`.
    fn needs_eager(&self, ex: &Expander, leaf: u32) -> bool {
        use concorde_expand::driver::DeferKind;
        use concorde_expand::isa::*;
        let a = &ex.arena;
        let i = leaf as usize;
        let kd = a.kind(i);
        let owner = a.parent[i];
        let (lo, hi) = (a.tok_lo[i] as usize, a.tok_hi[i] as usize);
        if kd == concorde_syntax::ast::CONST_INIT {
            // Skip pure macro-free, item-free, cfg-free `CONST_INIT` leaves of `const`, `static`, and defaulted
            // struct/variant `field` items.
            let eager = owner == NONE
                || !matches!(a.kind(owner as usize), k::CONST | k::STATIC | k::FIELD)
                || self.tokens_need_eager(ex, lo, hi, true);
            if eager {
                self.bump(&self.c_const_other);
            }
            return eager;
        }
        if kd != k::FN_BODY || owner == NONE || a.kind(owner as usize) != k::FN {
            // Anonymous consts (`ARRAY_LEN..=CONST_ARG`) and delegation target blocks (`REUSE`) stay eager.
            self.bump(&self.c_const_other);
            return true;
        }
        if let Some(d) = ex.deferred_at(lo as u32) {
            let dr = ex.deferred[d];
            return match dr.kind {
                // Builtin derive method bodies (`Clone`, `Debug`, `PartialEq`, ...) are macro-free & item-free and
                // materialized lock-free on demand by `Expander::parse_lazy_body_ro`.
                DeferKind::Derive { .. } => false,
                DeferKind::Rules { pc, n, .. } => {
                    use std::sync::atomic::Ordering::Relaxed;
                    const TMPL_UNKNOWN: u8 = 0;
                    const TMPL_LAZY: u8 = 1;
                    const TMPL_CHECK_ARGS: u8 = 2;
                    const TMPL_EAGER: u8 = 3;
                    let e = ex.expansions[dr.exp as usize];
                    let pcu = pc as usize;
                    let mut state = self.tmpl_state.get(pcu).map_or(TMPL_UNKNOWN, |a| a.load(Relaxed));
                    if state == TMPL_UNKNOWN {
                        let mut needs_args = false;
                        let mut tmpl_eager = false;
                        for ins in &ex.prog.code[pcu..(pc + n) as usize] {
                            match op(ins) {
                                T_COPY => {
                                    let dlo = ins[1] as usize;
                                    let dhi = dlo + ins[2] as usize;
                                    // Catch patterns split across `T_COPY` / `T_VAR` boundaries:
                                    // - `$mac!(` (`T_VAR` followed by `T_COPY` starting with `!(`)
                                    // - `const $NAME: ...` (`T_COPY` ending in `const`, not `*const`)
                                    // - `foo! $tt` (`T_COPY` ending in `ident !` with `F_JOINT == 0`)
                                    let starts_bang_open = dlo + 1 < dhi
                                        && ex.toks.kind[dlo] == concorde_expand::tok::kind::PUNCT
                                        && ex.toks.aux[dlo] == b'!' as u32
                                        && (ex.toks.flags[dlo] & concorde_expand::tok::F_JOINT) == 0
                                        && concorde_expand::tok::kind::is_open(ex.toks.kind[dlo + 1]);
                                    let ends_const = dlo < dhi
                                        && ex.toks.kind[dhi - 1] == concorde_expand::tok::kind::IDENT
                                        && ex.toks.aux[dhi - 1] == concorde_lex::sym::KW_CONST
                                        && !(dhi >= dlo + 2
                                            && ex.toks.kind[dhi - 2] == concorde_expand::tok::kind::PUNCT
                                            && ex.toks.aux[dhi - 2] == b'*' as u32);
                                    let ends_ident_bang = dhi >= dlo + 2
                                        && ex.toks.kind[dhi - 2] == concorde_expand::tok::kind::IDENT
                                        && ex.toks.kind[dhi - 1] == concorde_expand::tok::kind::PUNCT
                                        && ex.toks.aux[dhi - 1] == b'!' as u32
                                        && (ex.toks.flags[dhi - 1] & concorde_expand::tok::F_JOINT) == 0;
                                    if starts_bang_open
                                        || ends_const
                                        || ends_ident_bang
                                        || self.tokens_need_eager(ex, dlo, dhi, false)
                                    {
                                        tmpl_eager = true;
                                        break;
                                    }
                                }
                                T_VAR => {
                                    let frag = ex.prog.bind_info(e.arm, ins[1]).frag;
                                    // Only skip scanning `e.args` for strictly atomic fragments that cannot contain items,
                                    // `use`, `#[cfg]`, or macro invocations.
                                    if !matches!(frag, FK_IDENT | FK_LIFETIME | FK_LITERAL | FK_VIS) {
                                        needs_args = true;
                                    }
                                }
                                T_CONCAT => {
                                    tmpl_eager = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                        state = if tmpl_eager {
                            TMPL_EAGER
                        } else if needs_args {
                            TMPL_CHECK_ARGS
                        } else {
                            TMPL_LAZY
                        };
                        if let Some(slot) = self.tmpl_state.get(pcu) {
                            slot.store(state, Relaxed);
                        }
                    }
                    let eager = match state {
                        TMPL_LAZY => false,
                        TMPL_EAGER => true,
                        _ => {
                            let exp_idx = dr.exp as usize;
                            let mut astate = self.exp_args_state.get(exp_idx).map_or(0, |a| a.load(Relaxed));
                            if astate == 0 {
                                astate = if self.tokens_need_eager(ex, e.args.0 as usize, e.args.1 as usize, false) {
                                    2
                                } else {
                                    1
                                };
                                if let Some(slot) = self.exp_args_state.get(exp_idx) {
                                    slot.store(astate, Relaxed);
                                }
                            }
                            astate == 2
                        }
                    };
                    if eager {
                        self.bump(&self.c_rules_eager);
                    }
                    eager
                }
            };
        }
        let eager = self.tokens_need_eager(ex, lo, hi, true);
        if eager {
            self.bump(&self.c_plain_eager);
        }
        eager
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
    use concorde_expand::syntax_glue::Syn;
    use concorde_expand::tok::{Source, Symbols, Toks};
    use concorde_lex::cpu::CpuLexer;

    #[test]
    fn field_default_const_init_leaves_are_collected_and_macro_expanded() {
        let src = r#"
macro_rules! mk { () => { 40 + 2 }; }
pub struct S {
    pub plain: u32,
    pub with_macro: u32 = mk!(),
    pub with_lit: u32 = 7,
}
"#;
        let bytes = src.as_bytes().to_vec();
        let out = CpuLexer::new(1).lex_blocking(&bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(2).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let arena = parsed.arena.into_arena();
        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena,
            crates: vec![CrateInfo {
                name: "demo".into(),
                edition: 2024,
                root: 0,
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            }],
        });
        ex.start();
        ex.run(&mut syn, 8).unwrap();

        let leaves = unparsed_leaves(&ex, 0);
        assert_eq!(leaves.len(), 2, "expected only the 2 defaulted fields' CONST_INIT leaves, got {leaves:?}");
        for &leaf in &leaves {
            assert_eq!(ex.arena.kind(leaf as usize), concorde_syntax::ast::CONST_INIT);
            let owner = ex.arena.parent[leaf as usize];
            assert_eq!(ex.arena.kind(owner as usize), k::FIELD);
        }

        // Lazy filter keeps the macro-containing default eager (`mk!()`) and skips the macro-free literal (`7`).
        let lazy = LazyFilter::new(&mut ex, &[true]);
        let eager_leaves = unparsed_leaves_but(&ex, 0, &[], None, Some(&lazy));
        assert_eq!(eager_leaves, vec![leaves[0]], "expected only `with_macro = mk!()` to be eager under lazy filter");
        // `done_before` skips leaves `< before` in already-processed crates without re-running `LazyFilter`.
        let skipped_before = unparsed_leaves_but(&ex, 0, &[], Some((ex.arena.len(), &[true])), Some(&lazy));
        assert!(skipped_before.is_empty(), "expected done_before to skip prior leaves, got {skipped_before:?}");
        let kept_after = unparsed_leaves_but(&ex, 0, &[], Some((leaves[0] as usize, &[true])), Some(&lazy));
        assert_eq!(kept_after, vec![leaves[0]], "expected done_before to keep leaves >= before");

        // Full body expansion populates `ex.body_root` for both defaulted fields and expands `mk!()`.
        let st = expand_all(&mut ex, &mut syn, None, None, None).unwrap();
        assert!(ex.diags.is_empty(), "diags: {:?}", ex.diags);
        assert!(ex.syntax_errors.is_empty(), "syntax_errors: {:?}", ex.syntax_errors);
        assert_eq!(st.bodies, 2);
        assert_eq!(st.invocations, 1, "expected `mk!()` inside field default to expand");
        for &leaf in &leaves {
            assert!(ex.body_root.contains_key(&leaf), "missing body_root for field default leaf {leaf}");
        }
    }

    #[test]
    fn lazy_filter_scopes_attrs_fn_ptrs_raw_idents_and_contextual_union() {
        let src = r#"
pub fn lazy_used_local(cfg: usize, used: usize) -> usize { cfg + used }
pub fn lazy_fn_ptr(f: fn(u8) -> bool, g: extern "C" fn(u8)) -> bool { let _ = g; let r#type = f(1); r#type }
pub fn lazy_union_method(a: usize) -> usize { let union = a; a.union(union) }
pub fn eager_cfg_attr_inner() -> usize { #[cfg(test)] { 1 } 0 }
pub fn eager_inner_cfg_attr() -> usize { #![cfg(not(test))] 0 }
pub fn eager_inner_fn() -> usize { fn helper() -> usize { 1 } helper() }
pub fn eager_inner_union() -> usize { union U { a: u8 } 0 }
pub fn eager_extern_block() { extern "C" { fn abort(); } }
pub fn eager_macro_call() -> usize { assert!(true); 0 }
"#;
        let bytes = src.as_bytes().to_vec();
        let out = CpuLexer::new(1).lex_blocking(&bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(2).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let arena = parsed.arena.into_arena();
        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena,
            crates: vec![CrateInfo {
                name: "demo".into(),
                edition: 2024,
                root: 0,
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            }],
        });
        ex.start();
        let lazy = LazyFilter::new(&mut ex, &[true]);
        let eager_leaves = unparsed_leaves_but(&ex, 0, &[], None, Some(&lazy));
        let eager_names: Vec<String> = eager_leaves
            .iter()
            .map(|&leaf| {
                let owner = ex.arena.parent[leaf as usize] as usize;
                let sym = ex.arena.payload[owner];
                String::from_utf8_lossy(ex.syms.text(&ex.src, sym)).into_owned()
            })
            .collect();
        assert_eq!(
            eager_names,
            vec![
                "eager_cfg_attr_inner",
                "eager_inner_cfg_attr",
                "eager_inner_fn",
                "eager_inner_union",
                "eager_extern_block",
                "eager_macro_call",
            ]
        );
    }

    #[test]
    fn wave114_lazy_filter_memoizes_deferred_rules_templates_and_exp_args() {
        let src = r#"
macro_rules! gen_methods {
    ($a:ident, $b:ident, $e:expr) => {
        pub fn $a(x: usize) -> usize { x + 1 }
        pub fn $b(x: usize) -> usize { x + $e }
    };
}
macro_rules! gen_eager_tmpl {
    ($a:ident, $b:ident) => {
        pub fn $a() -> usize { assert!(true); 1 }
        pub fn $b() -> usize { 2 }
    };
}
gen_methods!(lazy_atomic_1, lazy_expr_1, 42);
gen_methods!(lazy_atomic_2, eager_expr_2, inner_mac!());
gen_eager_tmpl!(eager_tmpl_1, lazy_sibling_1);
"#;
        let bytes = src.as_bytes().to_vec();
        let out = CpuLexer::new(1).lex_blocking(&bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(2).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let arena = parsed.arena.into_arena();
        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena,
            crates: vec![CrateInfo {
                name: "demo".into(),
                edition: 2024,
                root: 0,
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            }],
        });
        ex.start();
        ex.run(&mut syn, 8).unwrap();
        assert!(!ex.deferred.is_empty(), "expected deferred macro_rules! bodies");

        let lazy = LazyFilter::new(&mut ex, &[true]);
        let eager_leaves = unparsed_leaves_but(&ex, 0, &[], None, Some(&lazy));
        let eager_names: Vec<String> = eager_leaves
            .iter()
            .map(|&leaf| {
                let owner = ex.arena.parent[leaf as usize] as usize;
                let sym = ex.arena.payload[owner];
                String::from_utf8_lossy(ex.syms.text(&ex.src, sym)).into_owned()
            })
            .collect();
        // `lazy_atomic_2` uses ONLY atomic `$a:ident` so it stays lazy even though `e.args` contains `inner_mac!()`;
        // `eager_expr_2` uses `$e:expr` with `inner_mac!()` in `e.args`, and `eager_tmpl_1` has `assert!()` in template.
        assert_eq!(eager_names, vec!["eager_expr_2", "eager_tmpl_1"]);
        // Verify both memo tables were populated cleanly.
        assert!(
            lazy.tmpl_state.iter().any(|s| s.load(std::sync::atomic::Ordering::Relaxed) != 0),
            "expected tmpl_state memo entries to be populated"
        );
        assert!(
            lazy.exp_args_state.iter().any(|s| s.load(std::sync::atomic::Ordering::Relaxed) != 0),
            "expected exp_args_state memo entries to be populated"
        );
    }

    #[test]
    fn wave139_has_body_leaf_16_neon_matches_scalar_across_all_lanes_and_boundaries() {
        use super::has_body_leaf_16;
        let mut heads = [0u32; 32];
        // Non-leaf boundary values (`89`, `95`) with upper flags set must never match.
        for (i, h) in heads.iter_mut().enumerate() {
            *h = if i & 1 == 0 { (0xABCD << 16) | 89 } else { (0x1234 << 16) | 95 };
        }
        for neon in [true, false] {
            assert!(!has_body_leaf_16(&heads, 0, neon));
            assert!(!has_body_leaf_16(&heads, 16, neon));
            for lane in 0..16usize {
                for kd in [90u32, 91, 92, 93, 94] {
                    let prev = heads[lane];
                    heads[lane] = (0xBEEF << 16) | kd;
                    assert!(has_body_leaf_16(&heads, 0, neon), "neon={neon} lane={lane} kd={kd}");
                    heads[lane] = prev;
                }
            }
        }
    }

    #[test]
    fn wave127_lazy_filter_marks_custom_attr_macros_eager_while_keeping_inert_attrs_lazy() {
        use concorde_expand::driver::{CrateInfo, ExpandInput, Expander};
        use concorde_expand::syntax_glue::Syn;
        use concorde_expand::tok::{Source, Symbols, Toks};
        use concorde_lex::cpu::CpuLexer;
        let src = r#"
            macro my_attr {
                attr() ($($t:tt)*) => { $($t)* };
            }
            fn lazy_inert(x: i32) -> i32 {
                #[allow(unused_variables)]
                let y = x + 1;
                y
            }
            fn eager_custom(x: i32) -> i32 {
                #[my_attr]
                let y = x + 1;
                y
            }
        "#;
        let bytes = src.as_bytes().to_vec();
        let out = CpuLexer::new(1).lex_blocking(&bytes, &[0, bytes.len() as u32]).unwrap();
        let toks = Toks::from_slices(out.kind(), out.flags(), out.lo(), out.hi(), out.aux());
        let syms = Symbols::new(out.sym_lo().to_vec(), out.sym_hi().to_vec());
        let mut syn = Syn::new(2).unwrap();
        let parsed = syn.parse(&toks, 0, toks.len(), &[0]).unwrap();
        assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
        let mut ex = Expander::new(ExpandInput {
            toks,
            src: Source::new(bytes),
            syms,
            arena: parsed.arena.into_arena(),
            crates: vec![CrateInfo {
                name: "demo".into(),
                edition: 2024,
                root: 0,
                cfg: Default::default(),
                env: vec![],
                deps: vec![],
            }],
        });
        ex.start();
        assert!(ex.has_custom_attr_macros(), "macro_rules! attr() must enable custom attr guard");
        let lazy = LazyFilter::new(&mut ex, &[true]);
        let eager_leaves = unparsed_leaves_but(&ex, 0, &[], None, Some(&lazy));
        let eager_names: Vec<String> = eager_leaves
            .iter()
            .map(|&leaf| {
                let owner = ex.arena.parent[leaf as usize] as usize;
                let sym = ex.arena.payload[owner];
                String::from_utf8_lossy(ex.syms.text(&ex.src, sym)).into_owned()
            })
            .collect();
        assert_eq!(eager_names, vec!["eager_custom"]);
    }
}
