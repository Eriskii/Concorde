//! The bridge's methods (`proc_macro::bridge`'s `with_api!` of 1.99.1, in its order), each answered from the
//! expansion's state (`state.rs`) or, for what needs the compiler, by asking it.

use super::state::{Diag, Server};
use super::stream::{get_stream, put_sp, put_stream};
use super::tokens::*;
use super::wire::{R, W};
use super::{bridge, print};

/// Whether `s` is a plain ASCII identifier (`[A-Za-z_][A-Za-z0-9_]*`): guaranteed to lex as a single non-raw
/// `Ident` token without Unicode normalization or a pipe round-trip to the compiler.
fn is_ascii_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    let c0 = b[0];
    if !((c0 >= b'a' && c0 <= b'z') || (c0 >= b'A' && c0 <= b'Z') || c0 == b'_') {
        return false;
    }
    let mut i = 1;
    while i < b.len() {
        let c = b[i];
        if !((c >= b'a' && c <= b'z') || (c >= b'A' && c <= b'Z') || (c >= b'0' && c <= b'9') || c == b'_') {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `s` is empty or ASCII whitespace only (` `, `\t`, `\n`, `\x0b`, `\x0c`, `\r`).
fn is_ascii_ws(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c != b' ' && (c < 9 || c > 13) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `s` is a plain unsuffixed ASCII decimal integer literal (`-?[0-9][0-9_]*`).
fn is_ascii_dec_int(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = if !b.is_empty() && b[0] == b'-' { 1 } else { 0 };
    if i >= b.len() || b[i] < b'0' || b[i] > b'9' {
        return false;
    }
    i += 1;
    while i < b.len() {
        let c = b[i];
        if !((c >= b'0' && c <= b'9') || c == b'_') {
            return false;
        }
        i += 1;
    }
    true
}

impl Server<'_> {
    /// A concatenation's base: the stream of the handle that follows (which ends), or a new one.
    fn base(&mut self, r: &mut R) -> Ts {
        match r.u8() {
            0 => {
                let h = r.u32();
                self.take(h)
            }
            _ => empty(),
        }
    }

    fn get_diag(&mut self, r: &mut R, depth: u32) {
        let level = r.u8();
        let msg = r.str().to_string();
        let n = r.usize();
        let spans: Vec<Sp> = (0..n).map(|_| r.u32()).map(|h| self.sp(h)).collect();
        // Children follow their parent, one level further down (`note:`, `help:`).
        self.scratch.diags.push(Diag { level: if depth > 0 && level == 0 { 2 } else { level }, msg, spans });
        let kids = r.usize();
        for _ in 0..kids {
            self.get_diag(r, depth + 1);
        }
    }
}

impl bridge::Dispatch for Server<'_> {
    fn dispatch(&mut self, req: &[u8]) -> &[u8] {
        let t = self.stats.as_ref().map(|_| std::time::Instant::now());
        // The answer is written over the last one's (a buffer per call cost an allocation and a free each).
        let mut w = std::mem::replace(&mut self.scratch.reply, W::none());
        w.clear();
        let this = std::panic::AssertUnwindSafe((&mut *self, &mut w));
        let r = std::panic::catch_unwind(move || {
            let this = this;
            let (s, w) = this.0;
            s.method(req, w)
        });
        if let (Some(t), Some(st)) = (t, self.stats.as_mut()) {
            let m = (req.first().copied().unwrap_or(0) as usize).min(31);
            st.calls[m] += 1;
            st.ns[m] += t.elapsed().as_nanos() as u64;
        }
        if let Err(e) = r {
            let msg = e
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| e.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            w.clear();
            w.u8(1);
            w.opt_str(Some(&format!("proc-macro server: {msg}")));
        }
        self.scratch.reply = w;
        self.scratch.reply.as_slice()
    }
}

impl Server<'_> {
    /// One bridge method (`with_api!`'s order); the answer is `Ok` and the method's value.
    fn method(&mut self, req: &[u8], w: &mut W) {
        let mut r = R::new(req);
        w.u8(0);
        match r.u8() {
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
                if is_ascii_dec_int(s) {
                    w.u8(0);
                    let cs = self.call_site;
                    self.put_lit(w, lit::INTEGER, 0, s, None, cs);
                } else {
                    self.begin_ask(1).str(s);
                    let b = self.send_ask();
                    {
                        let mut a = R::new(&b);
                        if a.u8() == 0 {
                            let (kind, hashes, sym) = (a.u8(), a.u8(), a.str());
                            let suffix = a.opt_str();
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
            4 => self.get_diag(&mut r, 0),
            // ts_drop
            5 => {
                let h = r.u32();
                self.take(h);
            }
            // ts_clone
            6 => {
                let ts = self.get(r.u32());
                let h = self.ts(ts);
                w.u32(h);
            }
            // ts_is_empty
            7 => w.bool(self.get(r.u32()).is_empty()),
            // ts_expand_expr: the compiler expands the expression's macro calls; a literal is the only success
            8 => {
                let ts = self.get(r.u32());
                let q = self.begin_ask(5);
                put_stream(q, &ts);
                let b = self.send_ask();
                {
                    let mut a = R::new(&b);
                    if a.u8() == 0 {
                        let out = get_stream(&mut a);
                        w.u8(0);
                        let h = self.ts(out);
                        w.u32(h);
                    } else {
                        w.u8(1);
                    }
                }
                self.recycle_ask(b);
            }
            // ts_from_str
            9 => {
                let s = r.str();
                if is_ascii_ws(s) {
                    w.u8(0);
                    let h = self.ts(empty());
                    w.u32(h);
                } else if is_ascii_ident(s) {
                    w.u8(0);
                    let cs = self.call_site;
                    let ts = std::rc::Rc::new(vec![Tree::Token(Tok::Ident { sym: Txt::new(s), raw: false }, ALONE, cs)]);
                    let h = self.ts(ts);
                    w.u32(h);
                } else {
                    let cs = self.call_site;
                    let q = self.begin_ask(0);
                    q.str(s);
                    put_sp(q, cs);
                    let b = self.send_ask();
                    {
                        let mut a = R::new(&b);
                        if a.u8() == 0 {
                            let ts = get_stream(&mut a);
                            w.u8(0);
                            let h = self.ts(ts);
                            w.u32(h);
                        } else {
                            w.u8(1);
                            w.str(a.str());
                        }
                    }
                    self.recycle_ask(b);
                }
            }
            // ts_to_string
            10 => w.str(&print::to_string(&self.get(r.u32()))),
            // ts_from_token_tree
            11 => {
                let t = self.get_tree(&mut r);
                let mut v = vec![];
                push_internal(&mut v, t);
                let h = self.ts(std::rc::Rc::new(v));
                w.u32(h);
            }
            // ts_concat_trees: the base extended in place when nothing else holds it
            12 => {
                let mut ts = self.base(&mut r);
                let v = std::rc::Rc::make_mut(&mut ts);
                let n = r.usize();
                v.reserve(n);
                for _ in 0..n {
                    let t = self.get_tree(&mut r);
                    push_internal(v, t);
                }
                let h = self.ts(ts);
                w.u32(h);
            }
            // ts_concat_streams
            13 => {
                let mut ts = self.base(&mut r);
                let v = std::rc::Rc::make_mut(&mut ts);
                let n = r.usize();
                for _ in 0..n {
                    let h = r.u32();
                    let s = self.take(h);
                    push_owned(v, s);
                }
                let h = self.ts(ts);
                w.u32(h);
            }
            // ts_into_trees
            14 => {
                let h = r.u32();
                let ts = self.take(h);
                let n = client_count(&ts);
                w.reserve(8 + n.saturating_mul(20));
                w.usize(n);
                self.put_client_trees(w, &ts);
            }
            // span_debug
            15 => {
                let s = self.sp(r.u32());
                w.str(&format!("#{} bytes({}..{})", s.ctx, s.lo, s.hi));
            }
            // span_parent: the invocation of the macro whose expansion made the span's context
            16 => {
                let s = self.sp(r.u32());
                match self.parent(s) {
                    Some(p) => {
                        w.u8(0);
                        let h = self.span(p);
                        w.u32(h);
                    }
                    None => w.u8(1),
                }
            }
            // span_source: the parents up to a span of the source itself
            17 => {
                let mut s = self.sp(r.u32());
                // Each parent is an earlier expansion's invocation: the chain ends (bounded all the same).
                for _ in 0..4096 {
                    match self.parent(s) {
                        Some(p) => s = p,
                        None => break,
                    }
                }
                let h = self.span(s);
                w.u32(h);
            }
            // span_byte_range
            18 => {
                let s = self.sp(r.u32());
                let i = self.span_info(s);
                w.usize(i.byte_lo as usize);
                w.usize(i.byte_hi as usize);
            }
            // span_start, span_end
            19 | 20 => {
                let tag = req[0];
                let s = self.sp(r.u32());
                let at = if tag == 19 { s.lo } else { s.hi };
                let h = self.span(Sp { lo: at, hi: at, ..s });
                w.u32(h);
            }
            // span_line
            21 => {
                let s = self.sp(r.u32());
                w.usize(self.span_info(s).line as usize);
            }
            // span_column
            22 => {
                let s = self.sp(r.u32());
                w.usize(self.span_info(s).col as usize);
            }
            // span_file
            23 => {
                let s = self.sp(r.u32());
                w.str(&self.span_info(s).file);
            }
            // span_local_file
            24 => {
                let s = self.sp(r.u32());
                let i = self.span_info(s);
                w.opt_str(i.local.as_deref());
            }
            // span_join
            25 => {
                let (a, b) = (self.sp(r.u32()), self.sp(r.u32()));
                if a.file == b.file && a.file != u32::MAX {
                    w.u8(0);
                    let h = self.span(a.to(b));
                    w.u32(h);
                } else {
                    w.u8(1);
                }
            }
            // span_subspan
            26 => {
                let s = self.sp(r.u32());
                let len = s.hi.saturating_sub(s.lo) as usize;
                let bound = |r: &mut R, inc: usize, unb: usize| -> Option<usize> {
                    match r.u8() {
                        0 => r.usize().checked_add(inc),
                        1 => r.usize().checked_add(1 - inc),
                        _ => Some(unb),
                    }
                };
                let start = bound(&mut r, 0, 0);
                let end = bound(&mut r, 1, len);
                match (start, end) {
                    (Some(a), Some(b)) if a < b && b <= len => {
                        w.u8(0);
                        let h = self.span(Sp { lo: s.lo + a as u32, hi: s.lo + b as u32, ..s });
                        w.u32(h);
                    }
                    _ => w.u8(1),
                }
            }
            // span_resolved_at
            27 => {
                let (s, at) = (self.sp(r.u32()), self.sp(r.u32()));
                let h = self.span(Sp { ctx: at.ctx, ..s });
                w.u32(h);
            }
            // span_source_text
            28 => {
                let s = self.sp(r.u32());
                let i = self.span_info(s);
                w.opt_str(i.text.as_deref());
            }
            // span_save_span
            29 => {
                let s = self.sp(r.u32());
                self.scratch.saved.push(s);
                w.usize(self.scratch.saved.len() - 1);
            }
            // span_recover_proc_macro_span
            30 => {
                let s = self.scratch.saved[r.usize()];
                let h = self.span(s);
                w.u32(h);
            }
            // symbol_normalize_and_validate_ident
            _ => {
                let s = r.str();
                if is_ascii_ident(s) {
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
    }
}
