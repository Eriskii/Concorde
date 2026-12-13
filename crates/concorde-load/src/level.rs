//! One level of module discovery: resolve files, read and lex them, header-parse, strip by cfg, find the next
//! level's files, and place everything in the global columns.

use crate::arena::ArenaView;
use crate::driver::Loader;
use crate::found::{Found, IncludeSite, Parent, mflag};
use crate::known::Known;
use crate::merge::{self, MergeIn, par};
use crate::modpath::DirCtx;
use crate::output::*;
use crate::parser::Batch;
use crate::passes::{self, PassCx};
use crate::pending::{PendKind, Pending, file_kind, lex_level, ms, resolve, span};
use crate::toks::{NONE, Toks};
use crate::walk::{Cur, FileCx as WalkFile, Level};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

pub(crate) struct Analysis {
    pub found: Vec<Found>,
    pub includes: Vec<(usize, IncludeSite)>,
    pub file_node_end: Vec<u32>,
}

impl Loaded {
    /// Runs one level over `pending` and returns the files the next level needs.
    pub(crate) fn run_level(
        &mut self,
        lo: &Loader,
        pending: Vec<Pending>,
        level: usize,
    ) -> Result<Vec<Pending>, String> {
        let t_level = Instant::now();
        let mut st = LevelStats { level, ..Default::default() };
        let pool = lo.lexer().pool();

        // 1. Resolve and place.
        let t0 = Instant::now();
        let resolved = resolve(pool, &pending);
        let mut missing = Vec::new();
        for (p, r) in pending.iter().zip(&resolved) {
            if r.is_none() {
                let list: Vec<_> = p.cands.iter().map(|c| c.0.display().to_string()).collect();
                let by = if p.includer != NONE {
                    format!(" (included from {})", self.files[p.includer as usize].path.display())
                } else if p.module != NONE && self.modules[p.module as usize].decl_file != NONE {
                    let d = self.modules[p.module as usize].decl_file as usize;
                    format!(" (declared in {})", self.files[d].path.display())
                } else {
                    String::new()
                };
                missing.push(format!("{} not found{by}", list.join(" or ")));
            }
        }
        if !missing.is_empty() {
            return Err(format!("{} file(s) not found: {}", missing.len(), missing.join("; ")));
        }
        let base = self.files.len();
        let mut order = Vec::new();
        for (i, (p, r)) in pending.iter().zip(resolved).enumerate() {
            let r = r.unwrap();
            if p.kind == PendKind::Data {
                let path = p.cands[r.cand].0.clone();
                if !self.data.iter().any(|d| d.path == path) {
                    self.data.push(DataFile { path, includer: p.includer, bytes: r.bytes.unwrap_or_default() });
                }
                continue;
            }
            let (a, size) = (self.src_len, r.size);
            if a + size > self.src.len() {
                return Err(format!("source capacity exceeded: {} bytes (LoadOptions::capacity.src_bytes)", a + size));
            }
            self.src_len = a + size;
            self.file_start.push(self.src_len as u32);
            let (path, rel) = p.cands[r.cand].clone();
            let (dir, mpath) = match p.kind {
                PendKind::Root => (DirCtx::crate_root(&path), Vec::new()),
                PendKind::Module => (DirCtx::of_file(&path, rel), p.path.clone()),
                _ => {
                    let f = &self.st.file_cx[p.includer as usize];
                    (f.dir.clone(), f.path.clone())
                }
            };
            let id = self.files.len() as u32;
            if p.kind == PendKind::Root {
                self.crates[p.crate_id as usize].root_file = id;
            } else if p.kind == PendKind::Module {
                let m = &mut self.modules[p.module as usize];
                m.body_file = id;
                m.flags |= mflag::LOADED;
            }
            self.files.push(FileRow {
                crate_id: p.crate_id,
                kind: file_kind(p.kind),
                module: p.module,
                includer: p.includer,
                level: level as u16,
                path,
            });
            self.st.file_cx.push(FileState { dir, path: mpath });
            order.push(i);
        }
        let n_files = order.len();
        st.files = n_files;
        st.resolve_ms = ms(t0);
        if n_files == 0 {
            st.total_ms = ms(t_level);
            self.stats.levels.push(st);
            return Ok(Vec::new());
        }
        let fs: Vec<u32> = self.file_start[base..=base + n_files].to_vec();
        st.bytes = (fs[n_files] - fs[0]) as usize;

        // 2. Read and lex.
        let t0 = Instant::now();
        let paths: Vec<&Path> = self.files[base..].iter().map(|f| f.path.as_path()).collect();
        let mut lex = lex_level(lo, self, &fs, &paths)?;
        // An older edition's keywords are identifiers (`concorde_lex::mark_edition`).
        for f in 0..n_files {
            let edition = self.crates[self.files[base + f].crate_id as usize].edition;
            if edition < 2024 {
                let (a, b) = (lex.file_token_start[f] as usize, lex.file_token_start[f + 1] as usize);
                lex.mark_edition(a, b, edition);
            }
        }
        st.lex_ms = ms(t0);
        st.tokens = lex.token_count();

        // 3. Header parse.
        let t0 = Instant::now();
        let batch = Batch { kind: lex.kind(), flags: lex.flags(), lo: lex.lo(), aux: lex.aux(), file_start: &fs };
        let parsed = lo.parser().parse(&batch)?;
        st.parse_ms = ms(t0);
        st.nodes = parsed.n_nodes();

        // 4. Strip, discover.
        let t0 = Instant::now();
        let (tok_base, node_base) = (self.n_tokens, self.n_nodes);
        if tok_base + st.tokens > self.cols.kind.cap() || node_base + st.nodes > self.cols.head.cap() {
            return Err("token or arena capacity exceeded (LoadOptions::capacity)".into());
        }
        let file_tok: Vec<u32> = lex.file_token_start.clone();
        let an = {
            let src = self.src.bytes();
            let t = Toks {
                kind: lex.kind(),
                flags: lex.flags(),
                lo: lex.lo(),
                hi: lex.hi(),
                aux: lex.aux(),
                tm: parsed.tree_match(),
                src,
            };
            let a = ArenaView {
                head: parsed.head(),
                parent: parsed.parent(),
                size: parsed.size(),
                tok_lo: parsed.tok_lo(),
                tok_hi: parsed.tok_hi(),
                payload: parsed.payload(),
                mark: &self.cols.mark.atomic()[node_base..node_base + st.nodes],
            };
            let known = Known::scan(src, lex.sym_lo(), lex.sym_hi());
            let strip = &self.cols.strip.atomic()[tok_base..tok_base + st.tokens];
            // A file whose parse failed has a partial arena: its error is reported, and its nodes are left alone.
            let mut broken = vec![false; n_files];
            for e in parsed.errors() {
                broken[e.file] = true;
            }
            let ends = passes::file_node_ends(&a, &file_tok, &broken);
            let sets: Vec<&crate::cfgset::CfgSet> =
                self.files[base..].iter().map(|f| &self.st.crate_cfg[f.crate_id as usize]).collect();
            let cfg_errors = AtomicU32::new(0);
            let cx = PassCx {
                t,
                a,
                known: &known,
                strip,
                file_tok: &file_tok,
                file_node_end: &ends,
                sets: &sets,
                broken: &broken,
                cfg_errors: &cfg_errors,
            };
            let lv = Level {
                t,
                a,
                known: &known,
                syms: crate::walk::SymSpans::Arrays { lo: lex.sym_lo(), hi: lex.sym_hi() },
                strip,
                lazy: self.st.opts.lazy,
            };
            let threads = if st.tokens < merge::SMALL_TOKENS { 1 } else { pool.threads() };
            let found: Mutex<Vec<(usize, Found)>> = Mutex::new(Vec::new());
            let cands: Mutex<Vec<(usize, Vec<u32>)>> = Mutex::new(Vec::new());
            let next = AtomicUsize::new(0);
            let (n_nodes, n_tok) = (st.nodes, st.tokens);
            let (files, file_cx) = (&self.files[base..], &self.st.file_cx[base..]);
            par(pool, threads, &|id| {
                let (a, b) = span(id, threads, n_nodes);
                passes::dead_pass(&cx, a, b);
                bar(pool, threads);
                loop {
                    let f = next.fetch_add(1, Relaxed);
                    if f >= n_files {
                        break;
                    }
                    let root = if f == 0 { 0 } else { ends[f - 1] as usize };
                    let mut out = Found::default();
                    if (ends[f] as usize) > root && !broken[f] && !lv.a.is_dead(root) {
                        let wf = WalkFile { lv: &lv, crate_id: files[f].crate_id, set: sets[f] };
                        let cur = Cur {
                            parent: Parent::Module(files[f].module),
                            dir: file_cx[f].dir.clone(),
                            path: file_cx[f].path.clone(),
                        };
                        wf.items(root, &cur, &mut out);
                    }
                    found.lock().unwrap().push((f, out));
                }
                bar(pool, threads);
                let (a, b) = span(id, threads, n_tok);
                let c = passes::strip_pass(&cx, a, b);
                cands.lock().unwrap().push((id, c));
            });
            let mut found = found.into_inner().unwrap();
            found.sort_by_key(|x| x.0);
            let mut cands = cands.into_inner().unwrap();
            cands.sort_by_key(|x| x.0);
            let cands: Vec<u32> = cands.into_iter().flat_map(|c| c.1).collect();
            let includes = passes::include_sites(&cx, &cands, &|f| files[f].path.clone());
            self.stats.cfg_errors += cfg_errors.load(Relaxed);
            Analysis { found: found.into_iter().map(|x| x.1).collect(), includes, file_node_end: ends }
        };
        st.analyze_ms = ms(t0);

        // 5. Tables and the next level's files.
        let (next, fixes) = self.book(base, (tok_base, node_base), &lex, &*parsed, &an)?;

        // 6. Place the batch in the global columns on the parser's pool, in the background: the next level is read
        // and lexed on the lexer's pool meanwhile (the placement of the previous level must be complete first, the
        // symbol numbering depends on the order).
        self.finish_merge()?;
        self.n_tokens += st.tokens;
        self.n_nodes += st.nodes;
        let (cols, syms, parser) = (self.cols.clone(), self.syms.clone(), lo.parser_arc());
        let region = self.src.region().clone();
        let (src_ptr, src_end) = (self.src.as_mut_ptr() as usize, self.src_len);
        let level_idx = self.stats.levels.len();
        let handle = std::thread::Builder::new()
            .name("concorde-load-merge".into())
            .spawn(move || {
                let t0 = Instant::now();
                // SAFETY: bytes `0..src_end` are final (the next level only writes behind them) and `region` keeps
                // the mapping alive.
                let src = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_end) };
                let inp = MergeIn { lex: &lex, parsed: &*parsed, src, tok_base, node_base };
                let r = merge::merge(&OnParser(parser), &cols, &syms, &inp);
                drop(region);
                r.map(|(map, _)| (map, ms(t0)))
            })
            .map_err(|e| format!("spawn: {e}"))?;
        self.st.inflight = Some(Inflight { handle, level: level_idx, fixes });
        if !self.st.opts.overlap_placement {
            // Placed before the level is counted as done: its time is part of this level's.
            st.total_ms = ms(t_level);
            self.stats.levels.push(st);
            self.finish_merge()?;
            self.stats.levels[level_idx].total_ms += self.stats.levels[level_idx].merge_ms;
            return Ok(next);
        }
        st.total_ms = ms(t_level);
        self.stats.levels.push(st);
        Ok(next)
    }

    /// Waits for the background placement of the last level and applies what depends on it (module names).
    pub(crate) fn finish_merge(&mut self) -> Result<(), String> {
        let Some(inf) = self.st.inflight.take() else { return Ok(()) };
        let (map, merge_ms) = inf.handle.join().map_err(|_| "placement thread panicked".to_string())??;
        for (m, local) in inf.fixes {
            self.modules[m as usize].name = map.get(local);
        }
        self.stats.levels[inf.level].merge_ms = merge_ms;
        Ok(())
    }
}

/// The parser's pool as a [`merge::Runner`].
struct OnParser(std::sync::Arc<dyn crate::parser::HeaderParser>);

impl merge::Runner for OnParser {
    fn threads(&self) -> usize {
        self.0.threads()
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        self.0.run(f)
    }
}

fn bar(pool: &concorde_lex::cpu::Pool, threads: usize) {
    if threads > 1 {
        pool.barrier();
    }
}
