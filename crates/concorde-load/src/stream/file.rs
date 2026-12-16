//! What a worker does with one file between its read and its placement, phase by phase: lex, classes and delimiter
//! matches, the walk on tokens (what the file declares), the hand-over to the graph (so the children can start),
//! parse, the passes over the arena and the check of the walk on tokens against the arena's.

use super::buf::FileBuf;
use super::check::{Shape, atomic_u8, stat_child};
use super::clock::Tick;
use super::place::Waiting;
use super::types::{Child, FileFound, IncludeChild, Job};
use super::worker::{Entry, LoadWorker, advance, keep_dense};
use super::{Shared, StreamError};
use crate::arena::ArenaView;
use crate::cfgset::CfgSet;
use crate::found::{Found, IncludeKind, IncludeSite, Parent, mflag};
use crate::output::DataFile;
use crate::passes::{self, PassCx};
use crate::pending::PendKind;
use crate::toks::{NONE, Toks};
use crate::walk::{Cur, FileCx as WalkFile, Level, SymSpans};
use concorde_lex::cpu::stream::{TokenOut, lex_file_into};
use concorde_syntax::cpu::{FileArena, FileParse, FileParser, FileTokens, FileTrees};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

/// Everything the phases of one file share.
pub(super) struct Work<'a> {
    pub sh: &'a Shared<'a>,
    pub job: &'a Job,
    pub worker: usize,
    pub buf: FileBuf,
    pub t: Toks<'a>,
    pub strip: &'a [AtomicU8],
    pub syms: SymSpans<'a>,
    pub set: &'a CfgSet,
    pub cur: Cur,
    pub cfg_errors: AtomicU32,
}

/// What discovery on tokens found in a file.
struct Discovery {
    found: Found,
    dead: bool,
    /// Every `include!`-family site in the tokens, live or not (the arena pass decides).
    candidates: Vec<u32>,
    /// The live ones as far as the tokens can tell.
    sites: Vec<(usize, IncludeSite)>,
    clean: bool,
}

/// Lexes the file into the worker's token arrays and publishes its token count.
#[inline(never)]
fn lex(sh: &Shared, lw: &mut LoadWorker, job: &Job) -> Result<(FileBuf, Waiting), String> {
    let (size, off) = (job.size as usize, job.offset as usize);
    let cap = size + 1;
    lw.tok.reset();
    if !lw.tok.reserve((cap * 20 + 256).max(8 << 20))? {
        unreachable!("nothing is allocated");
    }
    let mut buf = FileBuf::tokens(&mut lw.tok, cap).expect("reserved");
    let mut out = TokenOut { kind: buf.kind, flags: buf.flags, lo: buf.lo, hi: buf.hi, aux: buf.aux, n: 0 };
    // SAFETY: only this worker uses its lexer state until the barrier after the loop.
    buf.n = if let Some(n) =
        super::gpu_lex::try_lex_into(unsafe { sh.lexw[lw.id].get() }, sh.src_all(), off, size, &mut out)
    {
        n
    } else {
        let split = super::split::chunk_cuts(sh.src_all(), off, off + size, sh.pool.threads(), sh.opts.split_bytes)
            .and_then(|cuts| super::split::lex_split(sh, lw, &cuts, &mut out));
        match split {
            Some(n) => n,
            None => lex_file_into(unsafe { sh.lexw[lw.id].get() }, sh.src_all(), off, off + size, &mut out),
        }
    };
    // An older edition's keywords are identifiers (before the classes are made, in `trees`).
    let edition = sh.editions.get(job.crate_id as usize).copied().unwrap_or(2024);
    if edition < 2024 {
        // SAFETY: the arrays hold `buf.n` tokens; only this worker uses them.
        let (kind, flags, aux) = unsafe {
            (
                std::slice::from_raw_parts(buf.kind, buf.n),
                std::slice::from_raw_parts_mut(buf.flags, buf.n),
                std::slice::from_raw_parts(buf.aux, buf.n),
            )
        };
        concorde_lex::mark_edition(kind, flags, aux, edition);
    }
    // The token count is known: later files can learn their token place.
    let tw = sh.tchain.publish(job.idx as usize, buf.n as u32);
    Ok((buf, tw))
}

impl<'a> Work<'a> {
    /// Classes and delimiter matches.
    #[inline(never)]
    fn trees(&mut self, fp: &mut FileParser) -> FileTrees {
        let n = self.buf.n;
        // SAFETY: the arrays hold `n` entries; nothing else uses them yet.
        let toks = unsafe {
            FileTokens { kind: self.buf.kind(), flags: self.buf.flags(), lo: self.buf.lo(), aux: self.buf.aux() }
        };
        let (class, tm) = unsafe {
            (std::slice::from_raw_parts_mut(self.buf.class, n), std::slice::from_raw_parts_mut(self.buf.tm, n))
        };
        let trees = fp.trees(&toks, class, tm);
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(self.buf.strip, 0, n) };
        trees
    }

    pub(super) fn level(&self) -> Level<'a> {
        Level {
            t: self.t,
            a: ArenaView::empty(),
            known: &self.sh.known,
            syms: self.syms,
            strip: self.strip,
        }
    }

    /// The walk on tokens: the modules, `cfg_if!` branches and `include!` sites of the file.
    #[inline(never)]
    fn discover(&self, clean: bool) -> Discovery {
        let (sh, n) = (self.sh, self.buf.n);
        let lv = self.level();
        let wf = WalkFile { lv: &lv, crate_id: self.job.crate_id, set: self.set };
        let mut found = Found::default();
        let mut dead = false;
        if clean {
            dead = !wf.file_items(&self.cur, &mut found);
        }
        let mut sites = Vec::new();
        let mut candidates = Vec::new();
        if !dead {
            candidates = passes::include_candidates(&self.t, &sh.known, 0, n);
            let mut cands = candidates.clone();
            if !cands.is_empty() {
                // Includes inside items that `cfg` removes (`#[cfg(test)] mod tests { .. include_str!(..) }`) do not
                // count.
                let mut dead_items = Vec::new();
                let (start, _) = wf.file_start(&mut Found::default());
                wf.dead_item_ranges(start, n, &mut dead_items);
                cands.retain(|&c| !dead_items.iter().any(|&(a, b)| a <= c as usize && (c as usize) < b));
            }
            let cx = PassCx {
                t: self.t,
                a: ArenaView::empty(),
                known: &sh.known,
                strip: self.strip,
                file_tok: &[0, n as u32],
                file_node_end: &[0],
                sets: &[self.set],
                broken: &[false],
                cfg_errors: &self.cfg_errors,
            };
            sites = passes::include_sites(&cx, &cands, &|_| self.job.path.clone());
        }
        Discovery { found, dead, candidates, sites, clean }
    }

    /// Which files the declarations name: whether the candidates exist, how big they are; and the data files.
    #[inline(never)]
    fn children(&self, lw: &mut LoadWorker, d: &Discovery) -> (Vec<Option<Child>>, Vec<IncludeChild>) {
        let job = self.job;
        let mods = &d.found.mods;
        let load_indices: Vec<usize> = mods
            .iter()
            .enumerate()
            .filter_map(|(i, m)| {
                let loads = m.flags & (mflag::INLINE | mflag::CFG_FALSE) == 0 && !m.cands.is_empty();
                loads.then_some(i)
            })
            .collect();
        let mut kids: Vec<Option<Child>> = (0..mods.len()).map(|_| None).collect();
        if load_indices.len() >= 12 && self.sh.pool.threads() > 1 {
            let parts = (load_indices.len() / 6).min(self.sh.pool.threads()).max(2);
            let slots: Vec<concorde_lex::cpu::stream::Owned<Option<Child>>> =
                (0..load_indices.len()).map(|_| concorde_lex::cpu::stream::Owned::new(None)).collect();
            let crate_id = job.crate_id;
            let tasks = (1..parts)
                .map(|p| {
                    let lo = load_indices.len() * p / parts;
                    let hi = load_indices.len() * (p + 1) / parts;
                    let indices = &load_indices[lo..hi];
                    let slots_slice = &slots[lo..hi];
                    Box::new(move |_: &mut LoadWorker| {
                        for (&mi, slot) in indices.iter().zip(slots_slice) {
                            let m = &mods[mi];
                            let c = stat_child(&m.cands, crate_id, PendKind::Module, NONE, NONE, &m.path);
                            // SAFETY: each helper writes strictly disjoint `lo..hi` slots.
                            unsafe { *slot.get() = Some(c) };
                        }
                    }) as super::split::Help<'_>
                })
                .collect();
            let hi0 = load_indices.len() / parts;
            super::split::fork_join(self.sh, lw, tasks, |_| {
                for (&mi, slot) in load_indices[..hi0].iter().zip(&slots[..hi0]) {
                    let m = &mods[mi];
                    let c = stat_child(&m.cands, crate_id, PendKind::Module, NONE, NONE, &m.path);
                    // SAFETY: owner writes strictly disjoint `0..hi0` slots.
                    unsafe { *slot.get() = Some(c) };
                }
            });
            for (&mi, slot) in load_indices.iter().zip(slots) {
                // SAFETY: `fork_join` completed; `slot` is owned here.
                kids[mi] = unsafe { slot.get().take() };
            }
        } else {
            for mi in load_indices {
                let m = &mods[mi];
                kids[mi] = Some(stat_child(&m.cands, job.crate_id, PendKind::Module, NONE, NONE, &m.path));
            }
        }
        let includes = d
            .sites
            .iter()
            .map(|(_, s)| match s.kind {
                IncludeKind::Rust => IncludeChild {
                    doc: s.doc,
                    file: Some(stat_child(
                        &[(s.path.clone(), None)],
                        job.crate_id,
                        PendKind::Include,
                        job.module,
                        job.idx,
                        &[],
                    )),
                    data: None,
                },
                IncludeKind::Data if s.doc && !self.sh.opts.doc_includes => {
                    IncludeChild { doc: true, file: None, data: None }
                }
                IncludeKind::Data => IncludeChild {
                    doc: s.doc,
                    file: None,
                    data: Some(match std::fs::read(&s.path) {
                        Ok(bytes) => Ok(DataFile { path: s.path.clone(), includer: job.idx, bytes }),
                        Err(_) => Err(format!("{} not found", s.path.display())),
                    }),
                },
            })
            .collect();
        (kids, includes)
    }

    /// Documentation includes (`#[doc = include_str!(..)]`) load nothing unless asked for, so whether one is live
    /// only matters for the count of those skipped, which the arena pass makes.
    pub(super) fn used(&self, sites: &[(usize, IncludeSite)]) -> Vec<u32> {
        sites.iter().filter(|s| !s.1.doc || self.sh.opts.doc_includes).map(|s| s.1.tok).collect()
    }

    /// Hands the file's declarations to the graph, which queues the files they name.
    #[inline(never)]
    fn hand_over(&self, d: Discovery, kids: Vec<Option<Child>>, includes: Vec<IncludeChild>) -> Result<(), String> {
        let ff = FileFound { worker: self.worker as u16, found: d.found, dead: d.dead, kids, includes };
        let (jobs, garbage) = {
            let mut g = self.sh.graph.lock().unwrap();
            let (jobs, garbage) = g.file_done(self.job.level as usize, self.job.pos as usize, ff);
            if let Some(e) = g.error.take() {
                drop(g);
                drop(garbage);
                return Err(e);
            }
            if g.done {
                self.sh.finished.store(true, Ordering::Release);
            }
            (jobs, garbage)
        };
        self.sh.queue.push_all(jobs);
        drop(garbage);
        Ok(())
    }

    /// Parses the file and writes its arena into the worker's node arrays.
    #[inline(never)]
    fn parse(
        &mut self,
        lw: &mut LoadWorker,
        fp: &mut FileParser,
        trees: &FileTrees,
        stitched: Option<super::split::Stitched>,
    ) -> Result<FileParse, String> {
        let alloc_arena = |buf: &mut FileBuf, lw_nodes: &mut super::buf::Bump, m: usize| -> Result<FileArena<'_>, String> {
            lw_nodes.reset();
            lw_nodes.reserve((m * 28 + 256).max(4 << 20))?;
            buf.alloc_arena(lw_nodes, m).expect("reserved");
            // SAFETY: freshly allocated, `m` entries each, nothing else uses them.
            let s = |p: *mut u32| unsafe { std::slice::from_raw_parts_mut(p, m) };
            Ok(FileArena {
                head: s(buf.head),
                parent: s(buf.parent),
                size: s(buf.size),
                tok_lo: s(buf.tok_lo),
                tok_hi: s(buf.tok_hi),
                payload: s(buf.payload),
            })
        };
        if let Some(st) = stitched {
            let m = st.n_nodes;
            let mut arena = alloc_arena(&mut self.buf, &mut lw.nodes, m)?;
            st.write_into(&mut arena, &self.sh.ptable);
            return Ok(FileParse { n_nodes: m, error: None });
        }
        let parser = super::parser()?;
        // SAFETY: the arrays hold `n` entries and are not written during the parse.
        let (class, tm) = unsafe { (self.buf.class(), self.buf.tm()) };
        let toks = unsafe {
            FileTokens { kind: self.buf.kind(), flags: self.buf.flags(), lo: self.buf.lo(), aux: self.buf.aux() }
        };
        let parsed = fp.parse(parser, &toks, class, tm, trees)?;
        let mut arena = alloc_arena(&mut self.buf, &mut lw.nodes, parsed.n_nodes)?;
        fp.write_arena(&mut arena);
        Ok(parsed)
    }
}

/// Lexes, walks, parses and places one file whose bytes are in the source buffer.
pub fn process(sh: &Shared, lw: &mut LoadWorker, job: Job) -> Result<(), ()> {
    let fail = |msg: String| {
        sh.fail(StreamError::Fail(msg));
        Err(())
    };
    let t0 = Tick::now();
    let (buf, tw) = match lex(sh, lw, &job) {
        Ok(x) => x,
        Err(e) => return fail(e),
    };
    let n = buf.n;
    let t1 = Tick::now();
    lw.busy.lex += t1.since(t0);

    let mut fp = match lw.fp.take() {
        Some(fp) => fp,
        None => match FileParser::new() {
            Ok(fp) => fp,
            Err(e) => return fail(e),
        },
    };
    // SAFETY: only this worker uses its lexer state until the barrier after the loop.
    let lexw = unsafe { sh.lexw[lw.id].get() };
    let t = Toks {
        // SAFETY: the arrays hold `n` entries and are not written while the views are used.
        kind: unsafe { buf.kind() },
        flags: unsafe { buf.flags() },
        lo: unsafe { buf.lo() },
        hi: unsafe { buf.hi() },
        aux: unsafe { buf.aux() },
        tm: unsafe { buf.tm() },
        src: sh.src_all(),
    };
    let mut w = Work {
        sh,
        job: &job,
        worker: lw.id,
        buf,
        t,
        strip: atomic_u8(buf.strip, n),
        syms: SymSpans::Table(&lexw.tab.keys),
        set: &sh.sets[job.crate_id as usize],
        cur: Cur { parent: Parent::Module(job.module), dir: job.st.dir.clone(), path: job.st.path.clone() },
        cfg_errors: AtomicU32::new(0),
    };
    let trees = w.trees(&mut fp);
    let t2 = Tick::now();
    lw.busy.trees += t2.since(t1);

    // The walk on tokens and the hand-over to the graph; for a big file its parse pieces start on other workers
    // first (`split`), so they run while this worker walks it.
    let clean_trees = trees.perfect && trees.err == NONE;
    let walk = |lw: &mut LoadWorker| -> Result<(bool, Shape, Vec<u32>), StreamError> {
        let t2 = Tick::now();
        let mut d = w.discover(clean_trees);
        let t3 = Tick::now();
        lw.busy.walk += t3.since(t2);
        let (kids, includes) = w.children(lw, &d);
        let t4 = Tick::now();
        lw.busy.kids += t4.since(t3);
        // The shape of the walk on tokens stays for the check after parsing; the walk's result goes to the graph.
        let (clean, sig, candidates) = (d.clean, Shape::of(&d.found, w.used(&d.sites)), std::mem::take(&mut d.candidates));
        w.hand_over(d, kids, includes).map_err(|e| {
            // More files than the table holds: the level-by-level loader has no such limit.
            if e.starts_with("too many files") { StreamError::Mismatch(e) } else { StreamError::Fail(e) }
        })?;
        lw.busy.graph += Tick::now().since(t4);
        Ok((clean, sig, candidates))
    };
    // SAFETY: the arrays hold `n` entries and are not written any more.
    let st = unsafe {
        super::split::Toks {
            kind: buf.kind(),
            flags: buf.flags(),
            lo: buf.lo(),
            aux: buf.aux(),
            class: buf.class(),
            tm: buf.tm(),
        }
    };
    let cuts = if clean_trees {
        super::split::piece_cuts(&st, job.size as usize, sh.pool.threads(), sh.opts.split_bytes)
    } else {
        vec![]
    };
    let (walked, stitched) = if cuts.is_empty() {
        (walk(lw), None)
    } else {
        let (walked, r) = super::split::parse_split(sh, lw, &mut fp, st, &cuts, walk);
        (walked, Some(r))
    };
    let (clean, sig, candidates) = match walked {
        Ok(x) => x,
        Err(e) => {
            sh.fail(e);
            return Err(());
        }
    };
    let t5 = Tick::now();
    let stitched = match stitched.transpose() {
        Ok(s) => s.flatten(),
        Err(e) => return fail(e),
    };
    let parsed = match w.parse(lw, &mut fp, &trees, stitched) {
        Ok(p) => p,
        Err(e) => return fail(e),
    };
    // An internal error (the unit ran out of fuel) is no syntax error, and its arena is partial: stop here rather
    // than analyze a file without a root.
    if let Some((_, msg)) = &parsed.error
        && msg.starts_with(concorde_syntax::cpu::NO_PROGRESS)
    {
        return fail(format!("{}: {msg}", job.path.display()));
    }
    let m = parsed.n_nodes;
    w.buf.m = m;
    let nw = sh.nchain.publish(job.idx as usize, m as u32);
    let t6 = Tick::now();
    lw.busy.parse += t6.since(t5);

    let res = match w.analyze(lw, &sig, &candidates, clean, &trees, parsed) {
        Ok(r) => r,
        Err(e) => {
            sh.fail(e);
            return Err(());
        }
    };
    let t7 = Tick::now();
    lw.busy.analyze += t7.since(t6);

    lw.fp = Some(fp);
    // Place what can be placed now; keep a dense copy of the rest.
    let buf = w.buf;
    let mut res = res;
    res.span = (t0.since(sh.tick0), 0);
    let mut e = Entry { tb: None, tw, nw, res };
    match advance(sh, lw, &mut e, &buf) {
        Ok(true) => lw.busy.placed_now += 1,
        Ok(false) => {
            lw.busy.placed_late += 1;
            keep_dense(sh, lw, e, &buf)?;
        }
        Err(()) => return Err(()),
    }
    lw.busy.place += Tick::now().since(t7);
    if super::FILE_LOG.load(Ordering::Relaxed) {
        // When each phase ended, ms from the start of the job (`handed`: the walk and the hand-over, and for a file
        // parsed in pieces its first piece too).
        let f = |t: Tick| super::clock::ms(t.since(sh.tick0));
        let line = format!(
            "FILE {} lvl {} w {} toks {n} nodes {m} start {:.2} lexed {:.2} trees {:.2} handed {:.2} parsed {:.2} \
             analyzed {:.2} end {:.2} {}",
            job.idx,
            job.level,
            lw.id,
            f(t0),
            f(t1),
            f(t2),
            f(t5),
            f(t6),
            f(t7),
            f(Tick::now()),
            job.path.display()
        );
        super::FILE_LINES.lock().unwrap().push(line);
    }
    Ok(())
}
