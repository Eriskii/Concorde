//! Every body, parsed and macro-expanded in the front, ahead of resolve: the bodies of all fns, consts and statics
//! the crates define (also those of items declared inside bodies, which appear as their enclosing bodies are parsed),
//! so the splice can put them into the resolver's arena and items inside bodies get DefIds.

use crate::early::Early;
use crate::run::ms;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::{BodyStats, Expander};
use concorde_expand::parse::FragParser;
use concorde_expand::syntax_glue::Syn;

/// Rounds of nested bodies: a fn declared inside a body declares its own body, and so on.
const MAX_NESTING: usize = 32;

/// The body leaves (`FN_BODY`, `CONST_INIT` of a fn, const or static; a delegation's target block) that are not parsed
/// as bodies yet, in arena order: live (no dead node up the ancestor chain) and part of a crate (the chain ends at a
/// crate root, not at a file no `mod` declaration linked). A leaf that already has children (an initializer the header parser parsed in place,
/// a body a macro's output came with) is parsed again as a body like the others, as body preparation always did: its
/// macros are expanded and the splice emits the body in place of those children.
pub fn unparsed_leaves(ex: &Expander, from: usize) -> Vec<u32> {
    unparsed_leaves_but(ex, from, &[])
}

/// Raw pointer to disjoint worker output slots (`T: Send`, each index written at most once).
#[derive(Clone, Copy)]
struct SyncSlotPtr<T>(*mut T);
// SAFETY: each worker writes strictly disjoint indices of the backing allocation.
unsafe impl<T: Send> Sync for SyncSlotPtr<T> {}
impl<T> SyncSlotPtr<T> {
    #[inline]
    unsafe fn write(&self, i: usize, v: T) {
        // SAFETY: caller guarantees `i` is in bounds and exclusively owned by this worker.
        unsafe { *self.0.add(i) = v };
    }
}

/// `unparsed_leaves` but those of the crates `skip` marks (by expander crate id).
fn unparsed_leaves_but(ex: &Expander, from: usize, skip: &[bool]) -> Vec<u32> {
    let n = ex.arena.len().max(from);
    let chunks = (n - from).div_ceil(LEAF_CHUNK);
    if chunks < 2 {
        return leaves_in(ex, skip, from, n);
    }
    let mut found: Vec<Vec<u32>> = vec![vec![]; chunks];
    let slot_ptr = SyncSlotPtr(found.as_mut_ptr());
    ex.pool.for_each_claimed(chunks, 2, |c| {
        let lo = from + c * LEAF_CHUNK;
        let v = leaves_in(ex, skip, lo, (lo + LEAF_CHUNK).min(n));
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

/// `unparsed_leaves` among the nodes `lo..hi`.
fn leaves_in(ex: &Expander, skip: &[bool], lo: usize, hi: usize) -> Vec<u32> {
    let a = &ex.arena;
    let has_body_roots = !ex.body_root.is_empty();
    let in_roots = |r: u32| -> bool {
        if skip.is_empty() {
            ex.root_crate_of(r).is_some()
        } else {
            ex.root_crate_of(r).is_some_and(|c| !skip.get(c as usize).copied().unwrap_or(false))
        }
    };
    let mut out = vec![];
    // Contiguous methods/consts inside an `impl` or `mod` share the same ancestor `p = a.parent[owner]`; cache its
    // liveness + root membership to avoid repeating the ancestor walk and root lookup for every body leaf.
    let mut cached_p = NONE;
    let mut cached_ok = false;
    for (off, &h) in a.head[lo..hi].iter().enumerate() {
        let kd = (h & 0xFFFF) as u16;
        // An array length, discriminant or const argument of a header that declares a macro (`[u8; { macro_rules!
        // m { .. } m!() }]`): its macros are visible to the bodies (a `#[macro_export]` one in the whole crate), so it
        // is parsed with them; the others wait for the checker (`prepare_sig_consts`).
        let anon = match kd {
            k::FN_BODY | concorde_syntax::ast::CONST_INIT => false,
            concorde_syntax::ast::ARRAY_LEN..=concorde_syntax::ast::CONST_ARG => {
                if !declares_macro(ex, lo + off) {
                    continue;
                }
                true
            }
            _ => continue,
        };
        let i = lo + off;
        if has_body_roots && ex.body_root.contains_key(&(i as u32)) {
            continue;
        }
        let owner = a.parent[i];
        // A delegation's target block (`reuse path { target }`) is a body too (`splice/deleg.rs`).
        let ok = |kd: u16| matches!(kd, k::FN | k::CONST | k::STATIC) || kd == concorde_syntax::ast::REUSE;
        if owner == NONE || !(anon || ok(a.kind(owner as usize))) {
            continue;
        }
        if ex.dead[i] != 0 || ex.dead[owner as usize] != 0 {
            continue;
        }
        let p = a.parent[owner as usize];
        let live_in_crate = if p == NONE {
            in_roots(owner)
        } else if p == cached_p {
            cached_ok
        } else {
            // Up to the root: no dead node, and a crate root at the end. Bounded by the arena size (parent links of a
            // valid arena form a forest).
            let (mut n, mut live, mut steps) = (p, true, 0usize);
            while a.parent[n as usize] != NONE && steps <= a.len() {
                if ex.dead[n as usize] != 0 {
                    live = false;
                    break;
                }
                n = a.parent[n as usize];
                steps += 1;
            }
            let res = live && ex.dead[n as usize] == 0 && in_roots(n);
            cached_p = p;
            cached_ok = res;
            res
        };
        if live_in_crate {
            out.push(i as u32);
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
        Some((t, n)) => (Some(crate::adapt::room(ex, t, 0)), Some(crate::adapt::room(ex, 0, n))),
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
    let (plans, deferred, lexed) = if dtexts.is_empty() {
        let plans = ex.plan_deferred_bodies(&part)?;
        let deferred = match (&early, gpu) {
            (Some(_), Some(g)) => crate::deferred::Deferred::start(ex, g, &part.deferred_with(&plans))?,
            _ => None,
        };
        (plans, deferred, ex.lex_derived_texts(dtexts)?)
    } else {
        let (side, lexed) = std::thread::scope(|s| {
            let (exr, partr) = (&*ex, &part);
            let lex = s.spawn(move || exr.lex_derived_texts(dtexts));
            let side = (|| {
                let plans = exr.plan_deferred_bodies(partr)?;
                let deferred = match (&early, gpu) {
                    (Some(_), Some(g)) => crate::deferred::Deferred::start(exr, g, &partr.deferred_with(&plans))?,
                    _ => None,
                };
                Ok::<_, String>((plans, deferred))
            })();
            (side, lex.join())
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
        let st = ex.write_stage(plan);
        let outs = outs_room(ex);
        drop(span);
        let mut bs = BodyStats { bodies: st.order.len(), stage_ms: ms(t), ..Default::default() };
        let t = std::time::Instant::now();
        let span = concorde_cpu::trace::span("bodies: parse (early batch + late pieces)");
        let (base, first_roots, errors, es) = early.parse_staged(ex, syn, gpu, &st, &copies, nodes_room, deferred)?;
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
        bs.attach_ms = ms(t);
        drop(span);
        let _span = concorde_cpu::trace::span("bodies: expand macro calls");
        if let Some(r) = outs {
            r.join();
        }
        return ex.expand_in_bodies(first_seg, syn, bs);
    }
    let gpu = gpu.filter(|_| plan.tokens() >= GPU_MIN_TOKENS);
    let mut g = gpu.map(|(ctx, parser)| concorde_expand::syntax_glue::GpuSyn::new(ctx, parser));
    if let (Some(g), Some((ctx, parser))) = (g.as_mut(), gpu) {
        g.scratch = Some(parser.frag_scratch(ctx, plan.tokens(), plan.units())?);
    }
    let st = ex.write_stage(plan);
    let outs = outs_room(ex);
    drop(span);
    let n = st.order.len();
    let mut bs = BodyStats { bodies: n, stage_ms: ms(t), ..Default::default() };
    if n > 0 {
        let t = std::time::Instant::now();
        let _span = concorde_cpu::trace::span_with(|| format!("bodies: parse round ({} tokens)", st.hi - st.lo));
        let parsed = match g.as_mut() {
            Some(g) => {
                let p = g.parse_fragments(&ex.toks, st.lo, st.hi, &st.starts, &st.entries)?;
                if std::env::var_os("CONCORDE_DEFER_GPU_LOCK").is_some_and(|v| v == "1") {
                    concorde_gpu::release_lock_when_idle();
                }
                p
            }
            None => syn.parse_fragments(&ex.toks, st.lo, st.hi, &st.starts, &st.entries)?,
        };
        bs.parse_ms = ms(t);
        if let Some(g) = g.as_ref()
            && concorde_cpu::trace::front("")
        {
            eprintln!("[front] gpu parse {:?}, {} tokens", g.stats, st.hi - st.lo);
        }
        on_gpu_idle()?;
        let t = std::time::Instant::now();
        if let Some(r) = nodes_room {
            r.join();
        }
        ex.attach_bodies(&st, &parsed);
        bs.attach_ms = ms(t);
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
    expand_all_with_hook(ex, syn, gpu, early, room, skip, &mut || Ok(()))
}

/// `expand_all_but` with an `on_gpu_idle` callback invoked right after each body round's GPU parse completes (before
/// CPU linking & body macro expansion), allowing the caller to submit buffer residency on the idle GPU window.
pub(crate) fn expand_all_with_hook(
    ex: &mut Expander,
    syn: &mut Syn,
    gpu: Option<Gpu>,
    early: Option<Early>,
    room: Option<(usize, usize)>,
    skip: &[bool],
    on_gpu_idle: &mut dyn FnMut() -> Result<(), String>,
) -> Result<BodyStats, String> {
    let (mut early, mut room) = (early, room);
    let mut total = BodyStats::default();
    let mut from = 0;
    for _ in 0..MAX_NESTING {
        let span = concorde_cpu::trace::span("bodies: find leaves");
        let leaves = unparsed_leaves_but(ex, from, skip);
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
