//! Lowering on several threads, in rounds. Every function is lowered once, by one of `Opts::shards` shards, and the
//! output is the same on every run and for any thread count (it depends on the shard count).
//!
//! Each shard has its own lowering state, copied from the starting state (`main` and the `#[panic_handler]` declared,
//! nothing lowered: instance table, worklist, interner; the ADT table is shared) with fresh caches, and its own copy of
//! the module. Round 0: the roots are cut into blocks of consecutive roots, dealt to the shards by weight
//! (`partition`), and shard 0 also takes the starting worklist (what the entry calls). A shard lowers what it is dealt;
//! a root another shard owns is only declared (the merge sends its references to the owner's copy), and so is every
//! instance it is the first in its shard to need (a generic instance, closure, drop glue, shim): it asks for it. After
//! each round the driver's thread collects the asks of every shard in shard order, keeps the instances no earlier round
//! dealt (one per canonical key, `canon.rs`), and deals them by weight, largest first, each to the least loaded shard:
//! the next round. A shard dealt an instance it asked for lowers its own declaration; another reads the key back from
//! its canonical form into its own interner (`canon::decanon`). An instance without a canonical form (rare kinds) is
//! lowered by the shard that asked, at once. Rounds go on until no shard asks for anything new.
//!
//! A shard is not tied to a thread: each round is one task per shard, taken by whichever of `Opts::threads` threads is
//! free, the shards expected to take longest first, and the shard's state moves to that thread. There may be more shards
//! than threads, which evens out the rounds without changing the output.
//!
//! `merge.rs` then lays the shards' modules out after the base in shard order (each planned as soon as it and every
//! earlier one have finished); every reference to a function a shard only declared goes to the copy of the shard that
//! lowered it. What `main` reaches (the stubs among it, and the statics initialized before `main`, in phase A's order)
//! comes from replaying the shards' reference logs from the entry (`refs.rs`).
//!
//! What shards share is read-only during the rounds: facts, solver world, dump, expander arena, typed bodies, ADT table.

use crate::R;
use crate::canon::{Prefix, canon_key, decanon};
use crate::cx::Cx;
use crate::inst::{Key, kind};
use crate::merge::{self, Appendix, Base, FnRec, Merger, Shift};
use crate::refs::{Refs, ShardLog};
use crate::worklist::{Drain, Opts, Stats, Stub, What, is_user, what_of};
use concorde_check::facts::Facts;
use concorde_check::session::{Provider, Session};
use concorde_codegen::cpu::StencilCheck;
use concorde_codegen::ir::{Caps, FuncId, ModuleBuf, Op};
use concorde_cpu::trace;
use concorde_layout::{AdtTable, HeaderCx, LayoutCx};
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Tcx, World};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// The starting state, which every shard copies (in its own thread).
struct Phase<'a> {
    tcx: &'a Tcx,
    table: &'a Arc<AdtTable>,
    fids: &'a FxMap<Key, FuncId>,
    queue: &'a [Key],
    strs: &'a HashMap<Vec<u8>, u32>,
    vtables: &'a FxMap<(u32, u32), u32>,
    statics: &'a FxMap<u32, u32>,
    static_list: &'a [(u32, u32, u32)],
    user_krate: u32,
    user_file: &'a str,
    panic_handler: Option<u32>,
    locs: &'a HashMap<(String, u32, u32), u32>,
}

/// Everything one shard starts from.
struct Job<'a> {
    f: &'a Facts,
    w: &'a World,
    dump: &'a Dump<'a>,
    sess: Session<'a>,
    prov: Provider<'a>,
    phase: &'a Phase<'a>,
    /// The shard of every root, and this job's index.
    owners: &'a FxMap<u32, u32>,
    index: u32,
    roots: Vec<u32>,
    /// The base module, which the shard copies into a module of capacity `caps` (in its thread).
    base: &'a ModuleBuf,
    ctx: &'a concorde_gpu::MetalContext,
    caps: Caps,
}

// SAFETY: a job moves to one shard thread and is used only there. What it shares with the other shards (facts, solver
// world, dump and the GPU buffers it views, expander arena, typed bodies behind `Arc`, the starting state and base
// module it copies) is only read during the rounds; its module is its own (Metal buffer retain counts are atomic, and
// the device allocates from any thread).
unsafe impl Send for Job<'_> {}

/// What functions are (to name them) and their user flags, by function id.
type Names = Vec<(u32, What, bool)>;

/// What a shard is dealt for a round: one of its own asks of the last round (by index), or an instance another shard
/// asked for (its canonical form).
enum Deal {
    Own(u32),
    Form(Vec<u32>),
}

/// An instance a shard asks for: its function id there, and its canonical form with the form's hash.
struct Ask {
    fid: u32,
    hash: u64,
    form: Vec<u32>,
}

/// A shard's answer to a round: its asks, the function ids it declared for the round's `Deal::Form`s, in order, and
/// the ops and blocks its module has past the base so far.
#[derive(Default)]
struct Asks {
    asks: Vec<Ask>,
    declared: Vec<u32>,
    ops: usize,
    blocks: usize,
    /// The flat programs the shard walked in the round (`flat`), for the emitter.
    flat: Option<crate::flat::emit::Sealed>,
}

fn form_hash(f: &[u32]) -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::hash::BuildHasherDefault::<concorde_ty::solve_cpu::tcx::Fx>::default().build_hasher();
    for &w in f {
        h.write_u32(w);
    }
    h.write_usize(f.len());
    h.finish()
}

/// One shard's state across the rounds (moved between threads only as a whole, `Parked`).
struct Shard<'a> {
    index: u32,
    cx: Cx<'a>,
    m: ModuleBuf,
    base: Base,
    prefix: Prefix,
    st: Stats,
    dr: Drain,
    base_statics: usize,
    /// The keys of the last round's asks, in order (what `Deal::Own` names).
    asked: Vec<Key>,
    ms: f64,
    /// Per round: time, functions lowered, slowest function (ms, describe) — `CONCORDE_LOWER_TRACE`.
    trace: Vec<(f64, usize, f64, String)>,
    /// The free round: functions this shard lowered there (another shard may have lowered the same instance; the merge
    /// keeps one by canonical key), and instances it declared that an earlier round dealt (id, ledger index).
    free_fns: FxMap<u32, ()>,
    free_ext: Vec<(u32, u32)>,
}

/// What a shard hands back when the rounds are over.
struct Out {
    app: Appendix,
    st: Stats,
    /// Names and user flags of the shard's new functions, by shard function id.
    names: Names,
    refs: Refs,
    /// Each static the shard referenced, with the shard's function id of its initializer.
    inits: Vec<(u32, u32)>,
    /// The roots the shard only declared (another shard owns them): function id, def.
    ext_roots: Vec<(u32, u32)>,
    /// Instances the shard declared in the free round that an earlier round dealt: function id, ledger index.
    free_ext: Vec<(u32, u32)>,
    ms: f64,
    /// What of the shard's context is dead once it finished and big enough to free (`Grave`).
    grave: Grave,
    /// `CONCORDE_FLAT=check`: what the comparison found.
    flat_check: Option<crate::flat::CheckStats>,
}

/// The large owned parts of a finished shard's context, freed on a thread of their own after the merge
/// (`rounds`): its interner copy and its const evaluator's scratch (8 MiB interpreter stacks, scratch modules). The
/// rest of the context is left to the process's end. Freeing these before the exit takes them out of the kernel's
/// teardown (docs/SPEED.md, "Exit"). Held only to be freed.
#[allow(dead_code)]
struct Grave {
    tcx: Tcx,
    ceval: crate::ceval::Scratch,
}

/// The shards' graves and modules once merged, sent to the thread that frees them.
#[allow(dead_code)]
struct Dead(Vec<Grave>, Vec<Appendix>);

// SAFETY: plain memory and Metal buffers (whose release is thread-safe) that nothing references any more: the merge
// copied what it needed from the modules, and the graves were taken out of contexts that are never used again.
unsafe impl Send for Dead {}

// SAFETY: as for `Job`: the module and everything else in it belong to this shard alone.
unsafe impl Send for Out {}

/// Roots per block of `partition` (`CONCORDE_LOWER_BLOCK` overrides; 0 = one contiguous range per shard).
const BLOCK: usize = 64;

/// The roots cut into blocks of `BLOCK` consecutive roots, each block dealt to the shard with the least weight so far
/// (the lowest index on a tie; the weights computed on `threads` threads), so every shard gets a share of every region of
/// the crate graph.
fn partition(roots: &[u32], weight: impl Fn(u32) -> usize + Sync, shards: usize, threads: usize) -> Vec<Vec<u32>> {
    let chunk = roots.len().div_ceil(threads.max(1)).max(1);
    let weights: Vec<usize> = std::thread::scope(|s| {
        let hs: Vec<_> =
            roots.chunks(chunk).map(|c| s.spawn(|| c.iter().map(|&d| weight(d)).collect::<Vec<usize>>())).collect();
        hs.into_iter().flat_map(|h| h.join().expect("weights")).collect()
    });
    let shards = shards.max(1);
    let block = std::env::var("CONCORDE_LOWER_BLOCK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(BLOCK);
    if block > 0 {
        let mut out = vec![vec![]; shards];
        let mut load = vec![0usize; shards];
        for (c, w) in roots.chunks(block).zip(weights.chunks(block)) {
            let i = (0..shards).min_by_key(|&i| (load[i], i)).unwrap_or(0);
            out[i].extend_from_slice(c);
            load[i] += w.iter().sum::<usize>();
        }
        return out;
    }
    let total: usize = weights.iter().sum();
    let per = total.div_ceil(shards).max(1);
    let mut out = vec![vec![]];
    let mut acc = 0;
    for (&d, &w) in roots.iter().zip(&weights) {
        if acc >= per && out.len() < shards {
            out.push(vec![]);
            acc = 0;
        }
        acc += w;
        out.last_mut().unwrap().push(d);
    }
    out
}

/// A lowering context started from the state `ph`: copies of the instance table, worklist, statics, vtables, strings and
/// interner, the ADT table shared, with fresh caches.
fn start_cx<'a>(
    f: &'a Facts,
    w: &'a World,
    sess: Session<'a>,
    prov: Provider<'a>,
    dump: &'a Dump<'a>,
    ph: &Phase<'_>,
    owners: Option<(&'a FxMap<u32, u32>, u32)>,
) -> Cx<'a> {
    let tcx = {
        let _s = trace::span("lower: shard setup: interner");
        ph.tcx.clone()
    };
    let hcx = HeaderCx::with_table(dump, w, tcx, ph.table.clone());
    Cx {
        f,
        w,
        sess,
        prov,
        lc: LayoutCx::new(hcx),
        tls: FxMap::default(),
        nd: FxMap::default(),
        fids: ph.fids.clone(),
        queue: ph.queue.to_vec(),
        strs: ph.strs.clone(),
        vtables: ph.vtables.clone(),
        statics: ph.statics.clone(),
        static_list: ph.static_list.to_vec(),
        user_krate: ph.user_krate,
        small_reserve: 0,
        user_file: ph.user_file.to_string(),
        panic_handler: ph.panic_handler,
        tc: FxMap::default(),
        impl_trait: FxMap::default(),
        locs: ph.locs.clone(),
        line_starts: FxMap::default(),
        const_vals: HashMap::new(),
        const_active: vec![],
        evald: FxMap::default(),
        shapes_seen: Default::default(),
        bodies: 0,
        check_ms: 0.0,
        global_alloc: None,
        owners,
        ext_funcs: vec![],
        deferred: None,
        refs: None,
        ceval: Default::default(),
    }
}

impl<'a> Shard<'a> {
    /// Copies the starting state and declares the shard's roots (round 0's work; shard 0 also takes the starting
    /// worklist).
    fn new(j: Job<'a>) -> R<Shard<'a>> {
        let t0 = Instant::now();
        let _span = trace::span_with(|| format!("lower: shard {} setup", j.index));
        let sp = trace::span("lower: shard setup: module");
        let mut m = merge::fork(j.ctx, j.base, j.caps)?;
        drop(sp);
        let base = Base::of(&m);
        let ph = j.phase;
        let sp = trace::span("lower: shard setup: context");
        let mut cx = start_cx(j.f, j.w, j.sess, j.prov, j.dump, ph, Some((j.owners, j.index)));
        drop(sp);
        cx.deferred = Some(vec![]);
        cx.refs = Some(Box::default());
        let qi = if j.index == 0 { 0 } else { cx.queue.len() };
        let dr = Drain {
            slow: Default::default(),
            qi,
            statics_done: cx.static_list.len(),
            phase_a: false,
            stencils: StencilCheck::new(),
            flat: match crate::flat::Mode::from_env() {
                crate::flat::Mode::Off => None,
                mode => Some(Box::new(crate::flat::Shard::new(mode))),
            },
        };
        let mut st = Stats::default();
        for &d in &j.roots {
            let f = cx.func_id(&mut m, Key::item(d, vec![]));
            st.root_fids.push(f.0);
        }
        // Declaring roots is not a reference any function makes.
        if let Some(r) = cx.refs.as_deref_mut() {
            r.log.clear();
        }
        let base_statics = ph.static_list.len();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Shard {
            index: j.index,
            cx,
            m,
            base,
            prefix: Prefix::of(ph.tcx),
            st,
            dr,
            base_statics,
            asked: vec![],
            ms,
            trace: vec![],
            free_fns: FxMap::default(),
            free_ext: vec![],
        })
    }

    /// Lowers what the round deals (round 0: the roots, already queued), then what it asked for that has no canonical
    /// form; returns the canonical forms of the instances it asks for, in the order it first needed them.
    fn round(&mut self, deals: Vec<Deal>, free: Option<&Ledger>, opts: &Opts) -> R<Asks> {
        let t0 = Instant::now();
        let asked = std::mem::take(&mut self.asked);
        let mut declared = vec![];
        for d in deals {
            let key = match d {
                Deal::Own(i) => {
                    let key = asked[i as usize].clone();
                    if free.is_some() {
                        self.free_fns.insert(self.cx.fids[&key].0, ());
                    }
                    key
                }
                Deal::Form(f) => {
                    let key = decanon(&mut self.cx.lc.tcx.solver.tcx, &f)
                        .ok_or("lowering rounds: an instance's canonical form does not read back")?;
                    let id = match self.cx.fids.get(&key) {
                        Some(&id) => id,
                        None => {
                            let id = self.m.declare_func();
                            self.cx.fids.insert(key.clone(), id);
                            id
                        }
                    };
                    declared.push(id.0);
                    key
                }
            };
            self.cx.queue.push(key);
        }
        let mut forms = vec![];
        let n0 = self.st.spans.len();
        self.dr.slow = (0.0, String::new());
        loop {
            self.dr.run(&mut self.cx, &mut self.m, opts, &mut self.st)?;
            let asks = self.cx.deferred.as_mut().map(std::mem::take).unwrap_or_default();
            let mut local = false;
            for (fid, key) in asks {
                match canon_key(&self.cx.lc.tcx.solver.tcx, self.prefix, &key) {
                    // The last, free round: what an earlier round dealt is lowered there, the rest here.
                    Some(form) if free.is_some() => {
                        let led = free.unwrap_or_else(|| unreachable!());
                        match led.find(form_hash(&form), &form) {
                            Some(g) => self.free_ext.push((fid.0, g)),
                            None => {
                                self.free_fns.insert(fid.0, ());
                                self.cx.queue.push(key);
                                local = true;
                            }
                        }
                    }
                    Some(form) => {
                        forms.push(Ask { fid: fid.0, hash: form_hash(&form), form });
                        self.asked.push(key);
                    }
                    None => {
                        self.cx.queue.push(key);
                        local = true;
                    }
                }
            }
            if !local {
                break;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.ms += ms;
        let slow = std::mem::take(&mut self.dr.slow);
        self.trace.push((ms, self.st.spans.len() - n0, slow.0, slow.1));
        let flat = self.dr.flat.as_mut().filter(|f| f.mode.emits()).and_then(|f| f.seal());
        Ok(Asks {
            asks: forms,
            declared,
            ops: self.m.n_ops - self.base.ops,
            blocks: self.m.n_blocks - self.base.blocks,
            flat,
        })
    }

    /// The shard's module and what the merge and the replay need: its functions in the order it lowered them (then
    /// those it only declared), with their canonical keys.
    fn finish(mut self, placed: Vec<crate::flat::Placed>, bound: u64) -> R<Out> {
        let _span = trace::span_with(|| format!("lower: shard {} keys", self.index));
        self.place_flat(placed, bound)?;
        let flat_check = self.dr.flat.as_ref().map(|f| f.check.clone());
        let (base, mut st) = (self.base, std::mem::take(&mut self.st));
        let list: Vec<(u32, u32, u32)> = self.cx.static_list[self.base_statics..].to_vec();
        let mut statics = vec![];
        for (def, off, t) in list {
            let size = self.cx.tl(t).map_or(1, |l| l.size.max(1));
            statics.push((def, off, size));
        }
        let (cx, m) = (&self.cx, &self.m);
        let inits: Vec<(u32, u32)> = cx
            .static_list
            .iter()
            .filter_map(|&(def, _, _)| Some((def, cx.fids.get(&Key::item(def, vec![]))?.0)))
            .collect();
        // Lowered functions in the order of their ops, then the declared-only ones (other shards' roots, instances
        // dealt elsewhere): no ops or blocks, at the end. The driver resolves the latter (`Merger::finish`).
        let mut lowered = vec![false; m.n_funcs];
        for sp in &st.spans {
            lowered[sp.fid as usize] = true;
        }
        // Names of the functions the shard lowered (the others are named where they are lowered), canonical keys of
        // those it lowered in the free round, and the other shards' roots it declared.
        let (mut names, mut free_keys, mut ext_roots) = (vec![], FxMap::default(), vec![]);
        let tcx = &cx.lc.tcx.solver.tcx;
        for (k, f) in cx.fids.iter().filter(|(_, f)| f.0 as usize >= base.funcs) {
            if lowered[f.0 as usize] {
                names.push((f.0, what_of(cx, k), is_user(cx, k)));
                if self.free_fns.contains_key(&f.0) {
                    free_keys.insert(f.0, canon_key(tcx, self.prefix, k));
                }
            } else if k.kind == kind::ITEM && k.args.is_empty() {
                ext_roots.push((f.0, k.def));
            }
        }
        let mut funcs = Vec::with_capacity(m.n_funcs - base.funcs + 1);
        for sp in &st.spans {
            let key = free_keys.remove(&sp.fid).flatten();
            funcs.push(FnRec { fid: sp.fid, ops: sp.ops, blocks: sp.blocks, key, ext: false, flat: sp.flat });
        }
        let end = (m.n_ops as u32, m.n_blocks as u32);
        for (f, _) in lowered.iter().enumerate().skip(base.funcs).filter(|(_, l)| !**l) {
            let f = f as u32;
            funcs.push(FnRec {
                fid: f,
                ops: (end.0, end.0),
                blocks: (end.1, end.1),
                key: None,
                ext: true,
                flat: false,
            });
        }
        if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
            for (r, (ms, n, sms, sname)) in self.trace.iter().enumerate() {
                eprintln!("[shard {} round {r}] {ms:.2} ms, {n} functions, slowest {sms:.2} ms {sname}", self.index);
            }
            eprintln!(
                "[shard {}] lowered {} functions ({} ops, {} stubs, {} panics) in {:.1} ms",
                self.index,
                st.spans.len(),
                m.n_ops - base.ops,
                st.stubs.len(),
                st.stubs.iter().filter(|s| s.reason.starts_with("lowerer panicked")).count(),
                self.ms
            );
        }
        let refs = self.cx.refs.take().map(|r| *r).unwrap_or_default();
        st.stages.clear();
        let ms = self.ms;
        let Shard { mut cx, m, free_ext, .. } = self;
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        let grave =
            Grave { tcx: std::mem::replace(&mut cx.lc.tcx.solver.tcx, spare), ceval: std::mem::take(&mut cx.ceval) };
        // The process ends soon: freeing the rest of the shard's caches would only cost time.
        std::mem::forget(cx);
        let app = Appendix { m, statics, funcs };
        Ok(Out { app, st, names, refs, inits, ext_roots, free_ext, ms, grave, flat_check })
    }

    /// Points the records of the shard's flat functions at where the emitter put them (`placed`, in the order the shard
    /// walked them).
    fn place_flat(&mut self, placed: Vec<crate::flat::Placed>, bound: u64) -> R<()> {
        let mut it = placed.into_iter();
        for sp in self.st.spans.iter_mut().filter(|sp| sp.flat) {
            let (fid, ops, blocks) = it.next().ok_or("flat lowering: a function the shard walked was not emitted")?;
            if fid != sp.fid {
                return Err("flat lowering: the emitter's functions and the shard's records disagree".into());
            }
            (sp.ops, sp.blocks) = (ops, blocks);
            self.m.func_first_op.as_mut_slice()[fid as usize] = ops.0;
        }
        if it.next().is_some() {
            return Err("flat lowering: the emitter emitted functions the shard did not walk".into());
        }
        self.m.bound_words += bound;
        Ok(())
    }
}

/// The weight of an instance a round deals, from its canonical form: the typed nodes of its body (a closure's own
/// subtree), a constant for compiler-made bodies.
fn form_weight(sess: &Session<'_>, f: &[u32]) -> usize {
    let (k, def) = (f[0] as u8, f.get(1).copied().unwrap_or(0));
    match k {
        kind::ITEM => sess.typed.get(&def).map_or(8, |t| t.body.len().max(8)),
        kind::CLOSURE | kind::REIFY => sess
            .closures
            .get(&def)
            .and_then(|&(owner, node)| {
                let b = &sess.typed.get(&owner)?.body;
                ((node as usize) < b.len()).then(|| (b.end(node) - node) as usize)
            })
            .map_or(8, |n| n.max(8)),
        kind::DROP => 24,
        _ => 8,
    }
}

/// How far above the least loaded shard a shard that asked for an instance may be loaded and still be dealt it, in
/// percent of the round's mean load per shard (`CONCORDE_LOWER_SLACK` overrides). A shard that asked for an instance
/// has lowered its caller: the types, layouts and solver answers it needs are warm there.
const SLACK: usize = 25;

/// A round with fewer new asks than this is the last, free one (`deal`; `CONCORDE_LOWER_FREE` overrides, 0 = never).
const FREE_BELOW: usize = 1000;

/// The driver's record of the instances dealt: each one's canonical form (by global index, found by hash), the
/// shard that lowers it and its id there, and per shard the global index of each instance it declared.
#[derive(Default)]
struct Ledger {
    forms: Vec<Vec<u32>>,
    by_hash: FxMap<u64, Vec<u32>>,
    owner: Vec<(u32, u32)>,
    of: Vec<FxMap<u32, u32>>,
    /// Per shard: the instances of the last round's `Deal::Form`s (their ids come back with the next asks).
    pending: Vec<Vec<u32>>,
}

impl Ledger {
    fn find(&self, hash: u64, form: &[u32]) -> Option<u32> {
        self.by_hash.get(&hash)?.iter().copied().find(|&g| self.forms[g as usize] == form)
    }

    /// The shard that lowers what shard `s` declared as `fid`, and its id there (`None`: not an instance dealt).
    fn resolve(&self, s: usize, fid: u32) -> Option<(usize, u32)> {
        let &g = self.of.get(s)?.get(&fid)?;
        let (o, f) = self.owner[g as usize];
        (f != u32::MAX).then_some((o as usize, f))
    }
}

/// One round's asks dealt: the instances no earlier round dealt (one per canonical form, in shard order, then ask
/// order), largest first, each to the least loaded shard that asked for it unless that one is loaded more than `SLACK`
/// above the least loaded shard, which then takes it (the lowest index on ties); each shard's deals in ask order.
/// First records the ids the owners gave the last round's `Deal::Form`s.
///
/// When fewer than `free_below` asks are new, the round is the last, free one (the flag returned): each shard lowers
/// all its new asks itself and everything they need (except what an earlier round dealt) without further rounds; an
/// instance several shards need then is lowered by each and the merge keeps one copy by canonical key. A round's
/// barrier costs more than the few duplicates of the tail.
fn deal(
    asks: &mut [Asks],
    led: &mut Ledger,
    free_below: usize,
    weight: impl Fn(&[u32]) -> usize,
) -> (Vec<Vec<Deal>>, bool, Vec<usize>) {
    let n = asks.len();
    if led.of.len() < n {
        led.of.resize_with(n, FxMap::default);
        led.pending.resize_with(n, Vec::new);
    }
    for (s, a) in asks.iter().enumerate() {
        for (&g, &fid) in led.pending[s].iter().zip(&a.declared) {
            led.owner[g as usize].1 = fid;
            led.of[s].insert(fid, g);
        }
        led.pending[s].clear();
    }
    let new = asks.iter().flat_map(|a| &a.asks).filter(|a| led.find(a.hash, &a.form).is_none()).count();
    if new < free_below {
        let mut out: Vec<Vec<Deal>> = (0..n).map(|_| vec![]).collect();
        let mut load = vec![0usize; n];
        for (s, a) in asks.iter().enumerate() {
            for (i, ask) in a.asks.iter().enumerate() {
                match led.find(ask.hash, &ask.form) {
                    Some(g) => {
                        led.of[s].insert(ask.fid, g);
                    }
                    None => {
                        out[s].push(Deal::Own(i as u32));
                        load[s] += weight(&ask.form);
                    }
                }
            }
        }
        return (out, true, load);
    }
    struct Item {
        g: u32,
        weight: usize,
        askers: Vec<(usize, u32)>,
    }
    let first = led.forms.len() as u32;
    let mut items: Vec<Item> = vec![];
    for (s, a) in asks.iter_mut().enumerate() {
        for (i, ask) in a.asks.iter_mut().enumerate() {
            let g = match led.find(ask.hash, &ask.form) {
                Some(g) => {
                    if g >= first {
                        items[(g - first) as usize].askers.push((s, i as u32));
                    }
                    g
                }
                None => {
                    let g = led.forms.len() as u32;
                    let w = weight(&ask.form);
                    led.forms.push(std::mem::take(&mut ask.form));
                    led.by_hash.entry(ask.hash).or_default().push(g);
                    led.owner.push((u32::MAX, u32::MAX));
                    items.push(Item { g, weight: w, askers: vec![(s, i as u32)] });
                    g
                }
            };
            led.of[s].insert(ask.fid, g);
        }
    }
    let slack_pct = std::env::var("CONCORDE_LOWER_SLACK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(SLACK);
    let total: usize = items.iter().map(|it| it.weight).sum();
    let slack = total / n.max(1) * slack_pct / 100;
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&k| (std::cmp::Reverse(items[k].weight), k));
    let mut load = vec![0usize; n];
    let mut owner = vec![0usize; items.len()];
    for k in order {
        let it = &items[k];
        let least = (0..n).min_by_key(|&s| (load[s], s)).unwrap_or(0);
        let asker = it.askers.iter().map(|a| a.0).min_by_key(|&s| (load[s], s)).unwrap_or(least);
        let s = if load[asker] <= load[least] + slack { asker } else { least };
        load[s] += it.weight;
        owner[k] = s;
    }
    let mut out: Vec<Vec<Deal>> = (0..n).map(|_| vec![]).collect();
    for (k, it) in items.iter().enumerate() {
        let s = owner[k];
        match it.askers.iter().find(|a| a.0 == s) {
            Some(&(_, i)) => {
                led.owner[it.g as usize] = (s as u32, asks[s].asks[i as usize].fid);
                out[s].push(Deal::Own(i));
            }
            None => {
                led.owner[it.g as usize].0 = s as u32;
                led.pending[s].push(it.g);
                out[s].push(Deal::Form(led.forms[it.g as usize].clone()));
            }
        }
    }
    (out, false, load)
}

/// What a shard thread does with a shard next: a round (its deals, and whether it is the free round), or `Shard::finish`.
enum Task {
    Round(Vec<Deal>, bool),
    /// The end, with where the shard's flat functions went and their code bound.
    Finish(Vec<crate::flat::Placed>, u64),
}

/// The message board between the driver's thread and the shard threads: the tasks not yet taken (each for one shard,
/// in the order to take them: the largest expected first), each shard's asks of the last round, and the end.
struct Board {
    tasks: VecDeque<(usize, Task)>,
    asks: Vec<Option<R<Asks>>>,
    /// No more tasks will come: threads leave once `tasks` is empty.
    closed: bool,
}

/// A shard parked between its tasks. Shards are not `Send` (their caches hold `Rc`s), but every part of one shard
/// moves together and only one thread uses it at a time (its slot's lock hands it over), so it may change threads
/// between tasks; nothing in it is shared with another shard.
struct Parked<'a>(Shard<'a>);

// SAFETY: see `Parked`: the shard's own `Rc`s are never used from two threads at once, and what it shares with other
// shards is read-only during the rounds (as for `Job`).
unsafe impl Send for Parked<'_> {}

/// Shard indices by `load`, the largest first (the lowest index on ties): the order its tasks are taken in, so the
/// threads finish together (longest processing time first).
fn by_load(load: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..load.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(load[i]), i));
    order
}

/// What the rounds produce beside the merged module: the names of the shards' new functions (merged ids), the statics
/// initialized before `main` (initializer, data offset, def, in phase A's order) and the per-round counts and times.
pub(crate) struct Lowered {
    pub names: Names,
    pub inits: Vec<(FuncId, u32, u32)>,
}

/// Lowers `opts.roots` in rounds over `opts.shards` shards started from the state in `cx` and `m` (`main` and the
/// `#[panic_handler]` declared, nothing lowered), then merges the shards' modules after `m`. Adds the shards' counts,
/// stubs (reached from `main` or not) and roots to `st`.
pub(crate) fn rounds<'a>(
    cx: &mut Cx<'a>,
    m: &mut ModuleBuf,
    dump: &'a Dump<'a>,
    ctx: &concorde_gpu::MetalContext,
    opts: &Opts,
    st: &mut Stats,
) -> R<Lowered> {
    let t0 = Instant::now();
    let base = Base::of(m);
    // What the shards copy: `m` itself receives the merge.
    let span = trace::span("lower: copy the base");
    let bm = merge::fork(ctx, m, Caps { ops: base.ops.max(1), funcs: base.funcs.max(1), blocks: base.blocks.max(1) })?;
    drop(span);
    let typed = cx.sess.typed.clone();
    // Round 0 lowers roots only: a root weighs its typed nodes.
    let weight = |d: u32| -> usize { typed.get(&d).map_or(1, |tb| tb.body.len().max(1)) };
    let span = trace::span("lower: partition");
    let parts = partition(&opts.roots, weight, opts.shards, opts.threads);
    drop(span);
    let mut owners: FxMap<u32, u32> = FxMap::default();
    for (i, p) in parts.iter().enumerate() {
        owners.extend(p.iter().map(|&d| (d, i as u32)));
    }
    let shard_roots = parts.clone();
    // Each shard's module: the base plus room for its share (the whole program is far below these).
    let caps = Caps { ops: base.ops + (1 << 23), funcs: base.funcs + (1 << 18), blocks: base.blocks + (1 << 21) };
    let start: Vec<u32> = cx.queue.iter().map(|k| cx.fids[k].0).collect();
    let phase = Phase {
        tcx: &cx.lc.tcx.solver.tcx,
        table: cx.lc.tcx.table(),
        fids: &cx.fids,
        queue: &cx.queue,
        strs: &cx.strs,
        vtables: &cx.vtables,
        statics: &cx.statics,
        static_list: &cx.static_list,
        user_krate: cx.user_krate,
        user_file: &cx.user_file,
        panic_handler: cx.panic_handler,
        locs: &cx.locs,
    };
    let n = parts.len();
    let threads = opts.threads.clamp(1, n);
    let mut jobs: Vec<Option<Job>> = vec![];
    let (bm, owners) = (&bm, &owners);
    for (i, roots) in parts.into_iter().enumerate() {
        let sess = cx.sess.share();
        let (f, w, prov, phase, index) = (cx.f, cx.w, cx.prov, &phase, i as u32);
        jobs.push(Some(Job { f, w, dump, sess, prov, phase, owners, index, roots, base: bm, ctx, caps }));
    }
    let jobs = Mutex::new(jobs);
    // Round 0's order: shard 0 also lowers the starting worklist.
    let load0: Vec<usize> = shard_roots.iter().map(|r| r.iter().map(|&d| weight(d)).sum()).collect();
    let board = Mutex::new(Board {
        tasks: by_load(&load0).into_iter().map(|i| (i, Task::Round(vec![], false))).collect(),
        asks: (0..n).map(|_| None).collect(),
        closed: false,
    });
    let slots: Vec<Mutex<Option<Parked>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let (to_shards, to_driver) = (Condvar::new(), Condvar::new());
    let (outs, outs_ready): (Mutex<Vec<Option<R<Out>>>>, _) =
        (Mutex::new((0..n).map(|_| None).collect()), Condvar::new());
    let mut err: Option<String> = None;
    let mut round_stats: Vec<(usize, f64)> = vec![];
    let ledger = std::sync::RwLock::new(Ledger::default());
    let free_below =
        std::env::var("CONCORDE_LOWER_FREE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(FREE_BELOW);
    let fault = Fault::default();
    // The merge plans each shard as soon as it and every earlier one have finished (`Merger::add`).
    let mut mg = Merger::new(m, base);
    let mut apps = vec![];
    let mut graves = vec![];
    let mut rest = vec![];
    // Where each root and each instance was lowered: a root by its owner (`partition`), an instance by the shard the
    // ledger names.
    let mut root_of: FxMap<u32, (usize, u32)> = FxMap::default();
    let mut ext_roots: Vec<FxMap<u32, u32>> = vec![];
    let mut free_ext: Vec<FxMap<u32, u32>> = vec![];
    let mut t_rounds = 0.0;
    let mut flat_checks = vec![];
    // The flat output, and its batches, GPU and thread time and `gpucheck` differences.
    let mut flat_done: Option<(crate::flat::FlatOut, usize, f64, f64, Vec<String>)> = None;
    std::thread::scope(|s| {
        // The merge writes `m`'s ops and blocks past the base after the rounds; their pages (fresh memory) are faulted in
        // meanwhile, on a thread of its own, up to what the shards hold so far (the merge keeps at most that).
        let pf = {
            let (ops, blocks) =
                (&mut m.ops.as_mut_slice()[base.ops..], &mut m.block_first_op.as_mut_slice()[base.blocks..]);
            let fault = &fault;
            s.spawn(move || fault.run(ops, blocks))
        };
        for _ in 0..threads {
            let (jobs, board, slots, outs, to_shards, to_driver) =
                (&jobs, &board, &slots, &outs, &to_shards, &to_driver);
            let outs_ready = &outs_ready;
            let ledger = &ledger;
            std::thread::Builder::new()
                .stack_size(512 << 20)
                .spawn_scoped(s, move || {
                    // Tasks are taken in order by whichever thread is free; a shard's state moves to the thread that
                    // takes its task. Which thread runs a shard does not change what the shard does.
                    loop {
                        let (i, task) = {
                            let mut g = board.lock().unwrap();
                            loop {
                                if let Some(t) = g.tasks.pop_front() {
                                    break t;
                                }
                                if g.closed {
                                    return;
                                }
                                g = to_shards.wait(g).unwrap();
                            }
                        };
                        let mut slot = slots[i].lock().unwrap();
                        match task {
                            Task::Round(deals, free) => {
                                let mut deals = Some(deals);
                                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    let sh = match slot.as_mut() {
                                        Some(p) => &mut p.0,
                                        None => {
                                            let j = jobs.lock().unwrap()[i].take().expect("shard job");
                                            &mut slot.insert(Parked(Shard::new(j)?)).0
                                        }
                                    };
                                    let _span = trace::span_with(|| format!("lower: shard {i} round"));
                                    let led = free.then(|| ledger.read().unwrap());
                                    sh.round(deals.take().unwrap_or_default(), led.as_deref(), opts)
                                }))
                                .unwrap_or_else(|_| Err("lowering shard panicked".into()));
                                drop(slot);
                                board.lock().unwrap().asks[i] = Some(r);
                                to_driver.notify_all();
                            }
                            Task::Finish(placed, bound) => {
                                let r = match slot.take() {
                                    Some(p) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                        p.0.finish(placed, bound)
                                    }))
                                    .map_err(|_| "lowering shard panicked".to_string())
                                    .and_then(|r| r),
                                    None => Err("lowering shard was not started".into()),
                                };
                                drop(slot);
                                outs.lock().unwrap()[i] = Some(r);
                                outs_ready.notify_all();
                            }
                        }
                    }
                })
                .expect("lowering shard thread");
        }
        // The flat functions each round walked are emitted on a thread of their own while the next round runs
        // (`flat/emit.rs`); the shards finish once all are.
        let flat_mode = crate::flat::Mode::from_env();
        let (flat_tx, flat_rx) = std::sync::mpsc::channel::<Vec<(usize, crate::flat::emit::Sealed)>>();
        let mut flat_tx = flat_mode.emits().then_some(flat_tx);
        let mut flat_h = flat_mode.emits().then(|| {
            let sc = crate::flat::emit::SendCtx(ctx);
            s.spawn(move || {
                let sc = sc;
                let _span = trace::span("lower: flat emission");
                let mut em = crate::flat::emit::Emitter::new(flat_mode, Some(sc.0), n);
                let mut err = None;
                for round in flat_rx {
                    if err.is_none() {
                        err = em.run(round).err();
                    }
                }
                if err.is_none() {
                    err = em.finish().err();
                }
                err.map_or(Ok(em.done()), Err)
            })
        });
        // The rounds, from this thread.
        let sess = cx.sess.share();
        let mut tr = Instant::now();
        loop {
            let mut asks: Vec<Asks> = {
                let mut g = board.lock().unwrap();
                while g.asks.iter().any(|a| a.is_none()) {
                    g = to_driver.wait(g).unwrap();
                }
                let mut asks = vec![];
                for a in g.asks.iter_mut() {
                    match a.take().expect("asks") {
                        Ok(a) => asks.push(a),
                        Err(e) => {
                            err = err.take().or(Some(e));
                            asks.push(Asks::default());
                        }
                    }
                }
                asks
            };
            if let Some(tx) = &flat_tx {
                let round: Vec<_> =
                    asks.iter_mut().enumerate().filter_map(|(i, a)| a.flat.take().map(|f| (i, f))).collect();
                if !round.is_empty() {
                    let _ = tx.send(round);
                }
            }
            fault.ops.store(asks.iter().map(|a| a.ops).sum(), Ordering::Release);
            fault.blocks.store(asks.iter().map(|a| a.blocks).sum(), Ordering::Release);
            pf.thread().unpark();
            let span = trace::span("lower: deal a round");
            let (deals, free, load) =
                deal(&mut asks, &mut ledger.write().unwrap(), free_below, |f| form_weight(&sess, f));
            drop(span);
            let count: usize = deals.iter().map(|d| d.len()).sum();
            let now = Instant::now();
            round_stats.push((count, (now - tr).as_secs_f64() * 1e3));
            tr = now;
            let last = count == 0 || err.is_some();
            let (mut placed, mut bound) = (vec![vec![]; n], vec![0; n]);
            if last {
                drop(flat_tx.take());
                let tj = Instant::now();
                let joined = flat_h.take().map(|h| h.join());
                if std::env::var_os("CONCORDE_FLAT_TIME").is_some() {
                    eprintln!("flat: the rounds waited {:.2} ms for the emitter", tj.elapsed().as_secs_f64() * 1e3);
                }
                match joined {
                    Some(Ok(Ok(d))) => {
                        (placed, bound) = (d.placed, d.bound);
                        flat_done = Some((d.out, d.batches, d.gpu_ms, d.ms, d.mismatches));
                    }
                    Some(Ok(Err(e))) => err = err.take().or(Some(e)),
                    Some(Err(_)) => err = err.take().or(Some("flat emission panicked".into())),
                    None => {}
                }
            }
            let mut g = board.lock().unwrap();
            if last {
                if err.is_none() {
                    for (i, (p, b)) in placed.into_iter().zip(bound).enumerate() {
                        g.tasks.push_back((i, Task::Finish(p, b)));
                    }
                }
                g.closed = true;
            } else {
                let mut deals: Vec<Option<Vec<Deal>>> = deals.into_iter().map(Some).collect();
                for i in by_load(&load) {
                    g.tasks.push_back((i, Task::Round(deals[i].take().unwrap_or_default(), free)));
                }
            }
            drop(g);
            to_shards.notify_all();
            if last {
                break;
            }
        }
        fault.done.store(true, Ordering::Release);
        pf.thread().unpark();
        t_rounds = t0.elapsed().as_secs_f64() * 1e3;
        if err.is_some() {
            return;
        }
        // Each shard as it finishes, in shard order: planned for the merge while later shards still name theirs.
        let span = trace::span("lower: merge plan");
        for i in 0..n {
            let o = {
                let mut g = outs.lock().unwrap();
                loop {
                    if let Some(o) = g[i].take() {
                        break o;
                    }
                    g = outs_ready.wait(g).unwrap();
                }
            };
            let mut o = match o {
                Ok(o) => o,
                Err(e) => {
                    err = Some(e);
                    return;
                }
            };
            if let Err(e) = mg.add(&mut o.app) {
                err = Some(e);
                return;
            }
            for (&d, &f) in shard_roots[i].iter().zip(&o.st.root_fids) {
                root_of.insert(d, (i, f));
            }
            ext_roots.push(o.ext_roots.iter().copied().collect());
            free_ext.push(o.free_ext.iter().copied().collect::<FxMap<u32, u32>>());
            apps.push(o.app);
            graves.push(o.grave);
            rest.push((o.st, o.names, o.refs, o.inits, o.ms));
            flat_checks.extend(o.flat_check);
        }
        drop(span);
    });
    if let Some(e) = err {
        return Err(e);
    }
    if !flat_checks.is_empty() {
        crate::flat::report_check(&flat_checks);
    }
    let led = ledger.into_inner().unwrap();
    let resolve = |s: usize, f: u32| {
        led.resolve(s, f)
            .or_else(|| {
                let &g = free_ext.get(s)?.get(&f)?;
                let (o, of) = led.owner[g as usize];
                (of != u32::MAX).then_some((o as usize, of))
            })
            .or_else(|| ext_roots.get(s)?.get(&f).and_then(|d| root_of.get(d)).copied())
    };
    let span = trace::span("lower: merge write");
    let flat_out = flat_done.as_ref().map(|d| &d.0);
    let (shifts, merged_statics): (Vec<Shift>, FxMap<u32, u32>) = mg.finish(m, &apps, &resolve, flat_out)?;
    drop(span);
    let t_merge = t0.elapsed().as_secs_f64() * 1e3;
    // What `main` reaches.
    let span = trace::span("lower: what main reaches (replay)");
    let mut lowered: Vec<Option<(u32, u32, u32)>> = vec![None; m.n_funcs];
    for (s, (r, sh)) in rest.iter().zip(&shifts).enumerate() {
        for sp in r.0.spans.iter().filter(|sp| !sh.is_dropped(sp.fid)) {
            lowered[sh.func(sp.fid) as usize] = Some((s as u32, sp.log.0, sp.log.1));
        }
    }
    let funcs: Vec<Box<dyn Fn(u32) -> u32 + '_>> = shifts.iter().map(|sh| Box::new(move |f| sh.func(f)) as _).collect();
    let logs: Vec<ShardLog> = rest.iter().zip(&funcs).map(|(r, f)| ShardLog { refs: &r.2, func: f.as_ref() }).collect();
    let mut init_of: FxMap<u32, u32> = FxMap::default();
    for (r, sh) in rest.iter().zip(&shifts) {
        for &(def, f) in &r.3 {
            init_of.entry(def).or_insert(sh.func(f));
        }
    }
    let (reached, statics) = crate::refs::replay(m.n_funcs, &start, &lowered, &logs, |d| init_of.get(&d).copied());
    drop(logs);
    drop(span);
    let mut inits = vec![];
    for &def in &statics {
        let off = cx.statics.get(&def).or_else(|| merged_statics.get(&def)).copied();
        let (Some(off), Some(&f)) = (off, init_of.get(&def)) else {
            return Err(format!("lowering: static {} reached from main has no data or initializer", cx.path(def)));
        };
        inits.push((FuncId(f), off, def));
    }
    st.reach_funcs = reached.iter().filter(|&&r| r).count();
    st.reach_statics = statics.len();
    let mut all_statics: std::collections::HashSet<u32> = cx.static_list.iter().map(|s| s.0).collect();
    for a in &apps {
        all_statics.extend(a.statics.iter().map(|s| s.0));
    }
    st.all_statics = all_statics.len();
    let t_reach = t0.elapsed().as_secs_f64() * 1e3;
    if std::env::var_os("CONCORDE_LOWER_TRACE").is_some() {
        eprintln!(
            "[rounds] {} rounds (instances dealt, ms): {:?}; rounds done {t_rounds:.1} ms, merged {t_merge:.1} ms, \
             replayed {t_reach:.1} ms",
            round_stats.len(),
            round_stats.iter().map(|&(c, ms)| (c, (ms * 10.0).round() / 10.0)).collect::<Vec<_>>()
        );
    }
    let mut names = vec![];
    let mut dropped = 0;
    st.shard_ms = rest.iter().map(|r| r.4).collect();
    let flat_fns = rest.iter().map(|r| r.0.spans.iter().filter(|sp| sp.flat).count()).sum();
    st.flat = (flat_fns, flat_done.as_ref().map_or(0, |d| d.0.ops.len()), crate::flat::Mode::from_env().name());
    if let Some((_, batches, gpu_ms, ms, mism)) = &flat_done {
        st.stages.push(("  of which: flat emission, beside the rounds", *ms));
        if std::env::var_os("CONCORDE_FLAT_TIME").is_some() {
            eprintln!("flat emission: {batches} batches, {ms:.1} ms on its thread, GPU {gpu_ms:.2} ms");
        }
        if crate::flat::Mode::from_env() == crate::flat::Mode::GpuCheck {
            eprintln!("flat gpucheck: {} functions differ between the GPU and the twin", mism.len());
            for x in mism.iter().take(20) {
                eprintln!("  {x}");
            }
        }
    }
    for ((s, n, ..), sh) in rest.into_iter().zip(&shifts) {
        // A function left out of the merge (an earlier shard has the same instance) is counted once, there.
        let mut ok = s.ok;
        let mut stubbed = s.stubbed;
        for sp in s.spans.iter().filter(|sp| sh.is_dropped(sp.fid)) {
            let c = sp.class as usize;
            if sp.stubbed {
                stubbed[c] -= 1
            } else {
                ok[c] -= 1
            }
            dropped += 1;
        }
        for c in 0..ok.len() {
            st.ok[c] += ok[c];
            st.stubbed[c] += stubbed[c];
        }
        st.stubs.extend(s.stubs.into_iter().filter(|x| !sh.is_dropped(x.fid)).map(|x| {
            let fid = sh.func(x.fid);
            Stub { fid, reachable: reached[fid as usize], ..x }
        }));
        st.root_fids.extend(s.root_fids.iter().map(|&f| sh.func(f)));
        names.extend(n.into_iter().filter(|x| !sh.is_dropped(x.0)).map(|(f, what, user)| (sh.func(f), what, user)));
    }
    st.shared = dropped;
    st.reachable = reached;
    st.rounds = round_stats;
    st.stages = vec![
        ("  of which: shards, all rounds", t_rounds),
        ("  of which: merge", t_merge - t_rounds),
        ("  of which: what main reaches (replayed)", t_reach - t_merge),
    ];
    // The shards' modules are merged and their contexts done: what is big of them is freed on a thread of its own
    // (`CONCORDE_LOWER_FREE_DEAD=0` leaves it to the exit).
    let dead = Dead(graves, apps);
    if std::env::var_os("CONCORDE_LOWER_FREE_DEAD").is_none_or(|v| v != "0") {
        std::thread::spawn(move || {
            // Below the pool's workers (`Utility`), so that it takes only cores codegen leaves idle.
            concorde_cpu::Qos::Background.set_current();
            let _s = trace::span("lower: free the shards' graves and modules");
            drop(dead)
        });
    } else {
        std::mem::forget(dead);
    }
    Ok(Lowered { names, inits })
}

/// Targets of the merged module's page faulting (`Fault::run`): ops and blocks past the base, and the end of the rounds.
#[derive(Default)]
struct Fault {
    ops: AtomicUsize,
    blocks: AtomicUsize,
    done: AtomicBool,
}

impl Fault {
    /// Faults in the pages of `ops` and `blocks` (fresh, zero-filled memory nothing reads before the merge writes it) up
    /// to the targets as they grow, until `done`: one zero written per page.
    fn run(&self, ops: &mut [Op], blocks: &mut [u32]) {
        let _span = trace::span("lower: fault in the merged module's pages");
        const PAGE: usize = 16384;
        let (mut o, mut b) = (0, 0);
        loop {
            let done = self.done.load(Ordering::Acquire);
            let to = self.ops.load(Ordering::Acquire).min(ops.len());
            while o < to {
                ops[o] = Op::default();
                o += PAGE / std::mem::size_of::<Op>();
            }
            let to = self.blocks.load(Ordering::Acquire).min(blocks.len());
            while b < to {
                blocks[b] = 0;
                b += PAGE / std::mem::size_of::<u32>();
            }
            if done {
                return;
            }
            std::thread::park();
        }
    }
}
