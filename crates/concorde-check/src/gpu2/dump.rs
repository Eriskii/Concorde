//! The workloads of the gpu2 kernels, taken from a real build (`CONCORDE_GPU2_DUMP=<dir>` on a driver build with
//! `CONCORDE_ENV_TABLE=first`): the CPU check runs once on a copy of the prepared bodies, and its results become
//!
//! - `intern.bin`: the base interner and the stream of terms each body's typed results hold that the base lacks
//!   (`intern_requests`), for bulk interning;
//! - `probe.bin`: every method call with its final receiver type, name, traits in scope and today's pick, the
//!   method tables and the deref answers (`probe_src`), for method probing as a join.
//!
//! Nothing here changes the check: it reads its inputs and results.

use super::file::Sections;
use super::intern::{KIND_LIST, KIND_TY, Requests, wr};
use crate::ast::Body;
use crate::facts::Facts;
use crate::typed::TypedBody;
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tk};
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};
use concorde_ty::solve_cpu::{Tcx, World};
use std::sync::Arc;
use std::time::Instant;

/// Namespaces of the memo: a list's words mean different things by where it is used.
mod ns {
    pub const TY: u8 = 0;
    /// Types and consts (args lists, tuple lists).
    pub const ARGS: u8 = 1;
    /// `[header, inputs.., output]`.
    pub const FNPTR: u8 = 2;
    pub const DYN: u8 = 3;
    pub const CONST: u8 = 4;
}

/// Builds the request stream of `typed` (results in `dst`, whose first `base_types` entries and `base_pool` pool
/// words are the base the bodies started from): per body, every term its results reference that the base lacks,
/// children first, each once per body.
pub fn intern_requests(dst: &Tcx, base_types: usize, base_pool: usize, typed: &[Arc<TypedBody>]) -> Requests {
    let mut req = Requests::default();
    let mut memo: FxMap<(u8, u32), u32> = FxMap::default();
    let mut roots: Vec<u32> = vec![];
    for (bi, tb) in typed.iter().enumerate() {
        memo.clear();
        roots.clear();
        roots.extend_from_slice(&tb.ty);
        roots.extend_from_slice(&tb.pexp);
        roots.extend_from_slice(&tb.params);
        roots.push(tb.ret);
        let mut callees: Vec<_> = tb.callee.iter().collect();
        callees.sort_unstable_by_key(|x| x.0);
        for (_, (_, args)) in callees {
            roots.extend_from_slice(args);
        }
        let mut co: Vec<_> = tb.coerce_to.iter().map(|(&k, &v)| (k, v)).collect();
        co.sort_unstable();
        roots.extend(co.iter().map(|x| x.1));
        for cl in &tb.closures {
            roots.push(cl.ty);
            roots.extend_from_slice(&cl.params);
            roots.push(cl.ret);
            for c in &cl.caps {
                roots.push(c.place_ty);
                roots.push(c.field_ty);
            }
        }
        let mut p = Producer { dst, base_types, base_pool, req: &mut req, memo: &mut memo, body: bi as u32 };
        for &r in roots.iter() {
            p.word(r);
        }
    }
    req
}

struct Producer<'a> {
    dst: &'a Tcx,
    base_types: usize,
    base_pool: usize,
    req: &'a mut Requests,
    memo: &'a mut FxMap<(u8, u32), u32>,
    body: u32,
}

impl Producer<'_> {
    /// A type or const word of an args list: its request (made if needed), as `(word, wref)`.
    fn word(&mut self, x: u32) -> (u32, u8) {
        if x == UNSET || x == 0 {
            return (x, wr::PLAIN);
        }
        if x & CONST_TAG != 0 {
            return match self.term(ns::CONST, x & !CONST_TAG) {
                Some(r) => (r, wr::CONST),
                None => (x, wr::PLAIN),
            };
        }
        match self.term(ns::TY, x) {
            Some(r) => (r, wr::TY),
            None => (x, wr::PLAIN),
        }
    }

    fn list_word(&mut self, space: u8, l: u32) -> (u32, u8) {
        if l == 0 || l == UNSET || l == concorde_ty::consts::EMPTY_LIST {
            return (l, wr::PLAIN);
        }
        match self.term(space, l) {
            Some(r) => (r, wr::LIST),
            None => (l, wr::PLAIN),
        }
    }

    /// The request of term `id` in namespace `space`, or `None` for a term of the base. Recursion depth is the term's
    /// depth (types nest a few tens deep at most).
    fn term(&mut self, space: u8, id: u32) -> Option<u32> {
        let base = if space == ns::TY { (id as usize) < self.base_types } else { (id as usize) <= self.base_pool };
        if base {
            return None;
        }
        if let Some(&r) = self.memo.get(&(space, id)) {
            return Some(r);
        }
        let mut words: Vec<(u32, u8)> = vec![];
        let kind = if space == ns::TY {
            let [k, a, b, _] = self.dst.ents[id as usize];
            let (a, b) = match k {
                tk::TUPLE => (self.list_word(ns::ARGS, a), (b, wr::PLAIN)),
                tk::ARRAY => (self.word(a), self.list_word(ns::CONST, b)),
                tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => (self.word(a), (b, wr::PLAIN)),
                tk::FN_DEF
                | tk::CLOSURE
                | tk::ADT
                | tk::ALIAS_PROJ
                | tk::ALIAS_OPAQUE
                | tk::ALIAS_INHERENT
                | tk::ALIAS_FREE => ((a, wr::PLAIN), self.list_word(ns::ARGS, b)),
                tk::FN_PTR => (self.list_word(ns::FNPTR, a), (b, wr::PLAIN)),
                tk::DYN => (self.list_word(ns::DYN, a), (b, wr::PLAIN)),
                _ => ((a, wr::PLAIN), (b, wr::PLAIN)),
            };
            words.extend([(k, wr::PLAIN), a, b]);
            KIND_TY
        } else {
            let l = self.dst.list(id).to_vec();
            match space {
                ns::ARGS => words.extend(l.iter().map(|&e| self.word(e))),
                ns::FNPTR => {
                    words.push((l[0], wr::PLAIN));
                    words.extend(l[1..].iter().map(|&e| self.word(e)));
                }
                ns::DYN => {
                    let p = dyn_parts(&l);
                    for (i, &e) in l.iter().enumerate() {
                        let term = p.args.contains(&i) || (p.binds.contains(&i) && (i - p.binds.start) % 2 == 1);
                        words.push(if term { self.word(e) } else { (e, wr::PLAIN) });
                    }
                }
                _ => match l.first().copied() {
                    Some(ck::VALUE) => {
                        words.push((l[0], wr::PLAIN));
                        words.push(self.word(l[1]));
                        words.extend(l[2..].iter().map(|&e| (e, wr::PLAIN)));
                    }
                    Some(ck::UNEVAL) => {
                        words.push((l[0], wr::PLAIN));
                        words.push((l[1], wr::PLAIN));
                        words.push(self.list_word(ns::ARGS, l[2]));
                        words.extend(l[3..].iter().map(|&e| (e, wr::PLAIN)));
                    }
                    _ => words.extend(l.iter().map(|&e| (e, wr::PLAIN))),
                },
            }
            KIND_LIST
        };
        let r = self.req.n() as u32;
        let level =
            words.iter().filter(|w| w.1 != wr::PLAIN).map(|w| self.req.level[w.0 as usize] + 1).max().unwrap_or(0);
        self.req.kind.push(kind);
        self.req.off.push(self.req.words.len() as u32);
        self.req.len.push(words.len() as u32);
        self.req.level.push(level);
        self.req.body.push(self.body);
        for (w, t) in words {
            self.req.words.push(w);
            self.req.wref.push(t);
        }
        self.memo.insert((space, id), r);
        Some(r)
    }
}

pub fn put_requests(s: &mut Sections, req: &Requests) {
    s.put_bytes("rq_kind", req.kind.clone());
    s.put("rq_off", req.off.clone());
    s.put("rq_len", req.len.clone());
    s.put("rq_level", req.level.clone());
    s.put("rq_body", req.body.clone());
    s.put("rq_words", req.words.clone());
    s.put_bytes("rq_wref", req.wref.clone());
}

pub fn get_requests(s: &Sections) -> Result<Requests, String> {
    Ok(Requests {
        kind: s.get_bytes("rq_kind")?.to_vec(),
        off: s.get("rq_off")?.to_vec(),
        len: s.get("rq_len")?.to_vec(),
        level: s.get("rq_level")?.to_vec(),
        body: s.get("rq_body")?.to_vec(),
        words: s.get("rq_words")?.to_vec(),
        wref: s.get_bytes("rq_wref")?.to_vec(),
    })
}

pub fn put_ents(s: &mut Sections, name: &str, ents: &[[u32; 4]]) {
    s.put(name, ents.iter().flatten().copied().collect());
}

pub fn get_ents(s: &Sections, name: &str) -> Result<Vec<[u32; 4]>, String> {
    Ok(s.get(name)?.as_chunks::<4>().0.to_vec())
}

/// The dump of a build's check (`CONCORDE_GPU2_DUMP=<dir>`): checks copies of `bodies` with the CPU checker, then
/// writes the workloads. `wave` is the driver's chunk size (nodes, bodies).
pub fn maybe_write(f: &Facts, w: &World, tcx: &Tcx, bodies: &[Body], threads: usize, wave: (usize, usize)) {
    let Some(dir) = std::env::var_os("CONCORDE_GPU2_DUMP") else { return };
    let dir = std::path::PathBuf::from(dir);
    if let Err(e) = write(&dir, f, w, tcx, bodies, threads, wave) {
        eprintln!("[gpu2] dump failed: {e}");
    }
}

fn write(
    dir: &std::path::Path,
    f: &Facts,
    w: &World,
    tcx: &Tcx,
    bodies: &[Body],
    threads: usize,
    wave: (usize, usize),
) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let (tr, sh, dst) = crate::exec::run_typed_shared(f, w, tcx, bodies.to_vec(), threads, wave.0, wave.1, None, None);
    eprintln!(
        "[gpu2] checked {} bodies in {:.1} ms (check {:.1}, import {:.1}); interner {} -> {} types, pool {} -> {}",
        sh.ordered.len(),
        t0.elapsed().as_secs_f64() * 1e3,
        tr.check_ms,
        tr.import_ms,
        tcx.ents.len(),
        dst.ents.len(),
        tcx.pool.len(),
        dst.pool.len()
    );
    let t1 = Instant::now();
    let req = intern_requests(&dst, tcx.ents.len(), tcx.pool.len(), &sh.ordered);
    let mut s = Sections::default();
    put_ents(&mut s, "base_ents", &tcx.ents);
    s.put("base_pool", tcx.pool.clone());
    put_requests(&mut s, &req);
    s.write(&dir.join("intern.bin"))?;
    eprintln!(
        "[gpu2] intern.bin: {} requests ({} words, {} levels) in {:.1} ms",
        req.n(),
        req.words.len(),
        req.levels(),
        t1.elapsed().as_secs_f64() * 1e3
    );
    let t2 = Instant::now();
    let s = super::probe_src::extract(f, w, &dst, &sh.ordered)?;
    s.write(&dir.join("probe.bin"))?;
    eprintln!("[gpu2] probe.bin in {:.1} ms", t2.elapsed().as_secs_f64() * 1e3);
    Ok(())
}
