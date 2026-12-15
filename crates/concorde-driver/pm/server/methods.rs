//! The bridge's methods (`proc_macro::bridge`'s `with_api!` of 1.99.1, in its order), each answered from the
//! expansion's state (`state.rs`) or, for what needs the compiler, by asking it.

use super::state::{Diag, Server};
use super::stream::{get_stream, put_sp, put_stream};
use super::tokens::*;
use super::wire::{R, W};
use super::{bridge, lex, print};

impl Server<'_> {
    /// A concatenation's base: the stream of the handle that follows (which ends), or a new one.
    fn base(&mut self, r: &mut R) -> Result<Ts, &'static str> {
        match r.u8() {
            0 => {
                let h = r.u32();
                self.take(h)
            }
            _ => Ok(empty()),
        }
    }

    #[inline]
    fn put_ts_h(&mut self, w: &mut W, ts: Ts) {
        let h = self.ts(ts);
        w.u32(h);
    }

    #[inline]
    fn put_sp_h(&mut self, w: &mut W, s: Sp) {
        let h = self.span(s);
        w.u32(h);
    }

    fn get_diag(&mut self, r: &mut R, depth: u32) -> Result<(), &'static str> {
        let level = r.u8();
        let msg = r.str().to_string();
        let n = r.usize();
        let mut spans: Vec<Sp> = Vec::with_capacity(n);
        for _ in 0..n {
            spans.push(self.sp(r.u32())?);
        }
        // Children follow their parent, one level further down (`note:`, `help:`).
        self.scratch.diags.push(Diag { level: if depth > 0 && level == 0 { 2 } else { level }, msg, spans });
        let kids = r.usize();
        for _ in 0..kids {
            self.get_diag(r, depth + 1)?;
        }
        Ok(())
    }
}

impl bridge::Dispatch for Server<'_> {
    fn dispatch(&mut self, req: &[u8]) -> &[u8] {
        let t = self.stats.as_ref().map(|_| std::time::Instant::now());
        // The answer is written over the last one's (a buffer per call cost an allocation and a free each).
        let mut w = std::mem::replace(&mut self.scratch.reply, W::none());
        w.clear();
        let r = self.method(req, &mut w);
        if let (Some(t), Some(st)) = (t, self.stats.as_mut()) {
            let m = (req.first().copied().unwrap_or(0) as usize).min(31);
            st.calls[m] += 1;
            st.ns[m] += t.elapsed().as_nanos() as u64;
        }
        if let Err(msg) = r {
            w.clear();
            w.u8(1);
            w.opt_str(Some(msg));
        }
        self.scratch.reply = w;
        self.scratch.reply.as_slice()
    }
}

impl Server<'_> {
    /// One bridge method (`with_api!`'s order); the answer is `Ok` and the method's value.
    fn method(&mut self, req: &[u8], w: &mut W) -> Result<(), &'static str> {
        let mut r = R::new(req);
        w.u8(0);
        let op = r.u8();
        match op {
            // injected_env_var
            0 => {
                let k = r.str();
                w.opt_str(self.env.iter().find(|e| e.0 == k).map(|e| e.1.as_str()));
            }
            // track_env_var, track_path
            1 | 2 => {}
            // literal_from_str
            3 => {
                let s = r.str();
                if let Some((kind, hashes, sym, suffix)) = lex::lex_literal(s) {
                    w.u8(0);
                    let cs = self.call_site;
                    self.put_lit(w, kind, hashes, sym, suffix, cs);
                } else {
                    self.begin_ask(1).str(s);
                    let b = self.send_ask();
                    {
                        let mut a = R::new(&b);
                        if a.u8() == 0 {
                            let (kind, hashes, sym, suffix) = (a.u8(), a.u8(), a.str(), a.opt_str());
                            w.u8(0);
                            let cs = self.call_site;
                            self.put_lit(w, kind, hashes, sym, suffix, cs);
                        } else {
                            w.u8(1);
                            w.str(a.str());
                        }
                    }
                    self.recycle_ask(b);
                }
            }
            // emit_diagnostic
            4 => self.get_diag(&mut r, 0)?,
            // ts_drop
            5 => {
                let ts = self.take(r.u32())?;
                recycle_ts(ts);
            }
            // ts_clone
            6 => {
                let ts = self.get(r.u32())?;
                self.put_ts_h(w, ts);
            }
            // ts_is_empty
            7 => w.bool(self.get_ref(r.u32())?.is_empty()),
            // ts_expand_expr: the compiler expands the expression's macro calls; a literal is the only success
            8 => {
                let ts = self.get(r.u32())?;
                put_stream(self.begin_ask(5), &ts);
                let b = self.send_ask();
                {
                    let mut a = R::new(&b);
                    if a.u8() == 0 {
                        w.u8(0);
                        self.put_ts_h(w, get_stream(&mut a));
                    } else {
                        w.u8(1);
                    }
                }
                self.recycle_ask(b);
            }
            // ts_from_str
            9 => {
                let (s, cs) = (r.str(), self.call_site);
                if let Some(ts) = lex::lex_stream(s, cs) {
                    w.u8(0);
                    self.put_ts_h(w, ts);
                } else {
                    let q = self.begin_ask(0);
                    q.str(s);
                    put_sp(q, cs);
                    let b = self.send_ask();
                    {
                        let mut a = R::new(&b);
                        if a.u8() == 0 {
                            w.u8(0);
                            self.put_ts_h(w, get_stream(&mut a));
                        } else {
                            w.u8(1);
                            w.str(a.str());
                        }
                    }
                    self.recycle_ask(b);
                }
            }
            // ts_to_string
            10 => w.str(&print::to_string(self.get_ref(r.u32())?)),
            // ts_from_token_tree
            11 => {
                let t = self.get_tree(&mut r)?;
                let mut ts = alloc_ts(2);
                push_internal(std::rc::Rc::get_mut(&mut ts).unwrap(), t);
                self.put_ts_h(w, ts);
            }
            // ts_concat_trees: the base extended in place when nothing else holds it
            12 => {
                let mut ts = self.base(&mut r)?;
                let n = r.usize();
                if n > 0 {
                    let v = std::rc::Rc::make_mut(&mut ts);
                    v.reserve(n);
                    for _ in 0..n {
                        let t = self.get_tree(&mut r)?;
                        push_internal(v, t);
                    }
                }
                self.put_ts_h(w, ts);
            }
            // ts_concat_streams: adopts the first non-empty stream in O(1) when base is empty, skipping empty inputs
            13 => {
                let mut ts = self.base(&mut r)?;
                let (n, mut i) = (r.usize(), 0);
                while i < n && ts.is_empty() {
                    let s = self.take(r.u32())?;
                    i += 1;
                    if s.is_empty() {
                        recycle_ts(s);
                    } else {
                        recycle_ts(ts);
                        ts = s;
                    }
                }
                if i < n {
                    let v = std::rc::Rc::make_mut(&mut ts);
                    while i < n {
                        let s = self.take(r.u32())?;
                        i += 1;
                        if s.is_empty() {
                            recycle_ts(s);
                        } else {
                            push_owned(v, s);
                        }
                    }
                }
                self.put_ts_h(w, ts);
            }
            // ts_into_trees
            14 => {
                let ts = self.take(r.u32())?;
                if ts.is_empty() {
                    w.usize(0);
                } else {
                    let n = client_count(&ts);
                    w.reserve(8 + n.saturating_mul(20));
                    w.usize(n);
                    self.put_client_trees(w, &ts);
                }
                recycle_ts(ts);
            }
            // span_debug
            15 => {
                let s = self.sp(r.u32())?;
                w.str(&format!("#{} bytes({}..{})", s.ctx, s.lo, s.hi));
            }
            // span_parent: the invocation of the macro whose expansion made the span's context
            16 => {
                let s = self.sp(r.u32())?;
                match self.parent(s) {
                    Some(p) => {
                        w.u8(0);
                        self.put_sp_h(w, p);
                    }
                    None => w.u8(1),
                }
            }
            // span_source: the parents up to a span of the source itself
            17 => {
                let mut s = self.sp(r.u32())?;
                for _ in 0..4096 {
                    match self.parent(s) {
                        Some(p) => s = p,
                        None => break,
                    }
                }
                self.put_sp_h(w, s);
            }
            // span_byte_range, span_line, span_column, span_file, span_local_file, span_source_text
            18 | 21..=24 | 28 => {
                let s = self.sp(r.u32())?;
                let i = self.span_info(s);
                match op {
                    18 => {
                        w.usize(i.byte_lo as usize);
                        w.usize(i.byte_hi as usize);
                    }
                    21 => w.usize(i.line as usize),
                    22 => w.usize(i.col as usize),
                    23 => w.str(&i.file),
                    24 => w.opt_str(i.local.as_deref()),
                    _ => w.opt_str(i.text.as_deref()),
                }
            }
            // span_start, span_end
            19 | 20 => {
                let s = self.sp(r.u32())?;
                let at = if op == 19 { s.lo } else { s.hi };
                self.put_sp_h(w, Sp { lo: at, hi: at, ..s });
            }
            // span_join
            25 => {
                let (a, b) = (self.sp(r.u32())?, self.sp(r.u32())?);
                if a.file == b.file && a.file != u32::MAX {
                    w.u8(0);
                    self.put_sp_h(w, a.to(b));
                } else {
                    w.u8(1);
                }
            }
            // span_subspan
            26 => {
                let s = self.sp(r.u32())?;
                let len = s.hi.saturating_sub(s.lo) as usize;
                let bound = |r: &mut R, inc: usize, unb: usize| -> Option<usize> {
                    match r.u8() {
                        0 => r.usize().checked_add(inc),
                        1 => r.usize().checked_add(1 - inc),
                        _ => Some(unb),
                    }
                };
                match (bound(&mut r, 0, 0), bound(&mut r, 1, len)) {
                    (Some(a), Some(b)) if a < b && b <= len => {
                        w.u8(0);
                        self.put_sp_h(w, Sp { lo: s.lo + a as u32, hi: s.lo + b as u32, ..s });
                    }
                    _ => w.u8(1),
                }
            }
            // span_resolved_at
            27 => {
                let (s, at) = (self.sp(r.u32())?, self.sp(r.u32())?);
                self.put_sp_h(w, Sp { ctx: at.ctx, ..s });
            }
            // span_save_span
            29 => {
                let s = self.sp(r.u32())?;
                self.scratch.saved.push(s);
                w.usize(self.scratch.saved.len() - 1);
            }
            // span_recover_proc_macro_span
            30 => {
                let s = *self.scratch.saved.get(r.usize()).ok_or("proc-macro server: saved span index out of bounds")?;
                self.put_sp_h(w, s);
            }
            // symbol_normalize_and_validate_ident
            _ => {
                let s = r.str();
                if lex::is_ascii_ident(s) {
                    w.u8(0);
                    w.str(s);
                } else {
                    self.begin_ask(3).str(s);
                    let b = self.send_ask();
                    {
                        let mut a = R::new(&b);
                        if a.u8() == 0 {
                            w.u8(0);
                            w.str(a.str());
                        } else {
                            w.u8(1);
                        }
                    }
                    self.recycle_ask(b);
                }
            }
        }
        Ok(())
    }
}
