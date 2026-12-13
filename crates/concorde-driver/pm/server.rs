//! The proc-macro server of a Concorde macro host (`docs/ARCHITECTURE.md`, "Proc macros"): compiled from source into
//! the host executable with `proc_macro` (the client side of its bridge) and the proc-macro crates, it owns the token
//! streams, spans and diagnostics of every expansion, and speaks rustc's 1.99.1 bridge to the macros. The compiler
//! sends each invocation over a pipe and gets the output back; only what needs the compiler (lexing text, span
//! positions) goes back over the pipe while a macro runs.

mod bridge;
mod print;
mod tokens;
mod wire;

use std::collections::HashMap;
use std::io::{Read, Write};
use tokens::*;
use wire::{R, W};

/// A macro of the host: proc-macro crate (index among the host's), kind (0 derive, 1 attribute, 2 function-like),
/// name, helper attributes of a derive, and its client.
pub struct Decl {
    pub krate: u32,
    pub kind: u8,
    pub name: &'static str,
    pub attrs: &'static [&'static str],
    pub run: bridge::RunFn,
}

/// The macros of one proc-macro crate, as its `__concorde_proc_macros` lists them.
pub fn add(
    decls: &mut Vec<Decl>,
    krate: u32,
) -> impl FnMut(u8, &'static str, &'static [&'static str], proc_macro::bridge::client::Client) + '_ {
    move |kind, name, attrs, client| {
        // SAFETY: `Client` is `#[repr(C)]` around its `extern "C" fn(BridgeConfig) -> Buffer`.
        let run: bridge::RunFn = unsafe { std::mem::transmute(client) };
        decls.push(Decl { krate, kind, name, attrs, run });
    }
}

/// The pipe to the compiler: requests on stdin, answers on the descriptor `CONCORDE_PM_OUT` names (stdout stays the
/// macros' own, as rustc's).
struct Io {
    input: std::io::Stdin,
    out: std::fs::File,
}

impl Io {
    fn send(&mut self, w: &W) {
        let mut m = (w.b.len() as u32).to_le_bytes().to_vec();
        m.extend_from_slice(&w.b);
        self.out.write_all(&m).expect("proc-macro host: the compiler went away");
    }

    fn recv(&mut self) -> Vec<u8> {
        let mut n = [0u8; 4];
        let mut inp = self.input.lock();
        if inp.read_exact(&mut n).is_err() {
            std::process::exit(0);
        }
        let mut b = vec![0u8; u32::from_le_bytes(n) as usize];
        inp.read_exact(&mut b).expect("proc-macro host: a short message");
        b
    }
}

fn put_sp(w: &mut W, s: Sp) {
    w.u32(s.lo);
    w.u32(s.hi);
    w.u32(s.ctx);
    w.u32(s.file);
}

fn get_sp(r: &mut R) -> Sp {
    Sp { lo: r.u32(), hi: r.u32(), ctx: r.u32(), file: r.u32() }
}

/// A stream from the compiler: tokens with their spacing and span, groups as open/close tokens.
fn get_stream(r: &mut R) -> Ts {
    let n = r.u32() as usize;
    let mut stack: Vec<(u8, u8, Sp, Vec<Tree>)> = vec![];
    let mut cur: Vec<Tree> = vec![];
    for _ in 0..n {
        let tag = r.u8();
        let t = match tag {
            0 => {
                let (sym, raw) = (r.str().to_string(), r.bool());
                let sp = r.u8();
                Tree::Token(Tok::Ident { sym, raw }, sp, get_sp(r))
            }
            1 => {
                let (name, raw) = (r.str().to_string(), r.bool());
                let sp = r.u8();
                Tree::Token(Tok::Lifetime { name, raw }, sp, get_sp(r))
            }
            2 => {
                let (kind, hashes, sym) = (r.u8(), r.u8(), r.str().to_string());
                let suffix = r.opt_str().map(str::to_string);
                let sp = r.u8();
                Tree::Token(Tok::Lit { kind, hashes, sym, suffix }, sp, get_sp(r))
            }
            3 => {
                let op = r.str().to_string();
                let sp = r.u8();
                Tree::Token(Tok::Op(op), sp, get_sp(r))
            }
            4 => {
                let (delim, sp) = (r.u8(), r.u8());
                stack.push((delim, sp, get_sp(r), std::mem::take(&mut cur)));
                continue;
            }
            5 => {
                let sp = r.u8();
                let close = get_sp(r);
                let (delim, open_spacing, open, outer) = stack.pop().expect("proc-macro host: unbalanced stream");
                let inner = std::mem::replace(&mut cur, outer);
                Tree::Group { delim, open, close, open_spacing, close_spacing: sp, stream: std::rc::Rc::new(inner) }
            }
            _ => {
                let (inner, block, text) = (r.bool(), r.bool(), r.str().to_string());
                let sp = r.u8();
                Tree::Token(Tok::Doc { inner, block, text }, sp, get_sp(r))
            }
        };
        push_tree(&mut cur, t);
    }
    std::rc::Rc::new(cur)
}

fn count(ts: &[Tree]) -> u32 {
    ts.iter().map(|t| if let Tree::Group { stream, .. } = t { 2 + count(stream) } else { 1 }).sum()
}

/// A stream to the compiler, in `get_stream`'s format (operators glued).
fn put_stream(w: &mut W, ts: &[Tree]) {
    w.u32(count(ts));
    put_trees(w, ts);
}

fn put_trees(w: &mut W, ts: &[Tree]) {
    for t in ts {
        match t {
            Tree::Token(tok, sp, s) => {
                match tok {
                    Tok::Ident { sym, raw } => {
                        w.u8(0);
                        w.str(sym);
                        w.bool(*raw);
                    }
                    Tok::Lifetime { name, raw } => {
                        w.u8(1);
                        w.str(name);
                        w.bool(*raw);
                    }
                    Tok::Lit { kind, hashes, sym, suffix } => {
                        w.u8(2);
                        w.u8(*kind);
                        w.u8(*hashes);
                        w.str(sym);
                        w.opt_str(suffix.as_deref());
                    }
                    Tok::Op(op) => {
                        w.u8(3);
                        w.str(op);
                    }
                    Tok::Doc { inner, block, text } => {
                        w.u8(6);
                        w.bool(*inner);
                        w.bool(*block);
                        w.str(text);
                    }
                }
                w.u8(*sp);
                put_sp(w, *s);
            }
            Tree::Group { delim, open, close, open_spacing, close_spacing, stream } => {
                w.u8(4);
                w.u8(*delim);
                w.u8(*open_spacing);
                put_sp(w, *open);
                put_trees(w, stream);
                w.u8(5);
                w.u8(*close_spacing);
                put_sp(w, *close);
            }
        }
    }
}

/// What the compiler says about a span (`span_info`).
#[derive(Clone)]
struct SpanInfo {
    file: String,
    local: Option<String>,
    line: u32,
    col: u32,
    byte_lo: u32,
    byte_hi: u32,
    text: Option<String>,
}

struct Diag {
    level: u8,
    msg: String,
    spans: Vec<Sp>,
}

/// The server's state for one expansion (handles are valid within it, as the bridge's are).
struct Server<'a> {
    io: &'a mut Io,
    env: &'a [(String, String)],
    streams: Vec<Option<Ts>>,
    spans: Vec<Sp>,
    span_ix: HashMap<Sp, u32>,
    saved: Vec<Sp>,
    diags: Vec<Diag>,
    call_site: Sp,
    info: HashMap<Sp, SpanInfo>,
}

impl Server<'_> {
    fn ts(&mut self, ts: Ts) -> u32 {
        self.streams.push(Some(ts));
        self.streams.len() as u32
    }

    fn take(&mut self, h: u32) -> Ts {
        self.streams[h as usize - 1].take().expect("use-after-free in `proc_macro` handle")
    }

    fn get(&self, h: u32) -> Ts {
        self.streams[h as usize - 1].clone().expect("use-after-free in `proc_macro` handle")
    }

    fn span(&mut self, s: Sp) -> u32 {
        if let Some(&h) = self.span_ix.get(&s) {
            return h;
        }
        self.spans.push(s);
        let h = self.spans.len() as u32;
        self.span_ix.insert(s, h);
        h
    }

    fn sp(&self, h: u32) -> Sp {
        self.spans[h as usize - 1]
    }

    /// A request to the compiler, answered at once (the compiler serves it from its own state).
    fn ask(&mut self, w: &W) -> Vec<u8> {
        let mut m = W::new();
        m.u8(b'C');
        m.b.extend_from_slice(&w.b);
        self.io.send(&m);
        self.io.recv()
    }

    /// `Span::parent`, asked of the compiler (which knows the expansions).
    fn parent(&mut self, s: Sp) -> Option<Sp> {
        if s.ctx == 0 {
            return None;
        }
        let mut w = W::new();
        w.u8(4);
        put_sp(&mut w, s);
        let b = self.ask(&w);
        let mut r = R::new(&b);
        if r.u8() == 0 { Some(get_sp(&mut r)) } else { None }
    }

    fn span_info(&mut self, s: Sp) -> SpanInfo {
        if let Some(i) = self.info.get(&s) {
            return i.clone();
        }
        let mut w = W::new();
        w.u8(2);
        put_sp(&mut w, s);
        let b = self.ask(&w);
        let mut r = R::new(&b);
        let i = SpanInfo {
            file: r.str().to_string(),
            local: r.opt_str().map(str::to_string),
            line: r.u32(),
            col: r.u32(),
            byte_lo: r.u32(),
            byte_hi: r.u32(),
            text: r.opt_str().map(str::to_string),
        };
        self.info.insert(s, i.clone());
        i
    }

    fn get_tree(&mut self, r: &mut R) -> Client {
        match r.u8() {
            0 => {
                let delim = r.u8();
                let stream = if r.u8() == 0 {
                    let h = r.u32();
                    Some(self.take(h))
                } else {
                    None
                };
                let (open, close, _entire) = (r.u32(), r.u32(), r.u32());
                Client::Group { delim, stream, open: self.sp(open), close: self.sp(close) }
            }
            1 => {
                let (ch, joint, span) = (r.u8(), r.bool(), r.u32());
                Client::Punct { ch, joint, span: self.sp(span) }
            }
            2 => {
                let (sym, raw, span) = (r.str().to_string(), r.bool(), r.u32());
                Client::Ident { sym, raw, span: self.sp(span) }
            }
            _ => {
                let kind = r.u8();
                let hashes = if lit::is_raw(kind) { r.u8() } else { 0 };
                let sym = r.str().to_string();
                let suffix = r.opt_str().map(str::to_string);
                let span = r.u32();
                Client::Lit { kind, hashes, sym, suffix, span: self.sp(span) }
            }
        }
    }

    fn put_lit(&mut self, w: &mut W, kind: u8, hashes: u8, sym: &str, suffix: Option<&str>, span: Sp) {
        w.u8(kind);
        if lit::is_raw(kind) {
            w.u8(hashes);
        }
        w.str(sym);
        w.opt_str(suffix);
        let h = self.span(span);
        w.u32(h);
    }

    fn put_tree(&mut self, w: &mut W, t: Client) {
        match t {
            Client::Group { delim, stream, open, close } => {
                w.u8(0);
                w.u8(delim);
                match stream {
                    Some(s) => {
                        w.u8(0);
                        let h = self.ts(s);
                        w.u32(h);
                    }
                    None => w.u8(1),
                }
                let (o, c, e) = (self.span(open), self.span(close), self.span(open.to(close)));
                w.u32(o);
                w.u32(c);
                w.u32(e);
            }
            Client::Punct { ch, joint, span } => {
                w.u8(1);
                w.u8(ch);
                w.bool(joint);
                let h = self.span(span);
                w.u32(h);
            }
            Client::Ident { sym, raw, span } => {
                w.u8(2);
                w.str(&sym);
                w.bool(raw);
                let h = self.span(span);
                w.u32(h);
            }
            Client::Lit { kind, hashes, sym, suffix, span } => {
                w.u8(3);
                self.put_lit(w, kind, hashes, &sym, suffix.as_deref(), span);
            }
        }
    }

    fn get_diag(&mut self, r: &mut R, depth: u32) {
        let level = r.u8();
        let msg = r.str().to_string();
        let n = r.usize();
        let spans: Vec<Sp> = (0..n).map(|_| r.u32()).map(|h| self.sp(h)).collect();
        // Children follow their parent, one level further down (`note:`, `help:`).
        self.diags.push(Diag { level: if depth > 0 && level == 0 { 2 } else { level }, msg, spans });
        let kids = r.usize();
        for _ in 0..kids {
            self.get_diag(r, depth + 1);
        }
    }
}

impl bridge::Dispatch for Server<'_> {
    fn dispatch(&mut self, req: &[u8]) -> Vec<u8> {
        let this = std::panic::AssertUnwindSafe(&mut *self);
        let r = std::panic::catch_unwind(move || {
            let this = this;
            this.0.method(req)
        });
        match r {
            Ok(b) => b,
            Err(e) => {
                let msg = e
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| e.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                let mut w = W::new();
                w.u8(1);
                w.opt_str(Some(&format!("proc-macro server: {msg}")));
                w.b
            }
        }
    }
}

impl Server<'_> {
    /// One bridge method (`with_api!`'s order); the answer is `Ok` and the method's value.
    fn method(&mut self, req: &[u8]) -> Vec<u8> {
        let mut r = R::new(req);
        let mut w = W::new();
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
                let s = r.str().to_string();
                let mut q = W::new();
                q.u8(1);
                q.str(&s);
                let b = self.ask(&q);
                let mut a = R::new(&b);
                if a.u8() == 0 {
                    let (kind, hashes, sym) = (a.u8(), a.u8(), a.str().to_string());
                    let suffix = a.opt_str().map(str::to_string);
                    w.u8(0);
                    let cs = self.call_site;
                    self.put_lit(&mut w, kind, hashes, &sym, suffix.as_deref(), cs);
                } else {
                    w.u8(1);
                    w.str(a.str());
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
                let mut q = W::new();
                q.u8(5);
                put_stream(&mut q, &ts);
                let b = self.ask(&q);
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
            // ts_from_str
            9 => {
                let s = r.str().to_string();
                let mut q = W::new();
                q.u8(0);
                q.str(&s);
                put_sp(&mut q, self.call_site);
                let b = self.ask(&q);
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
            // ts_to_string
            10 => w.str(&print::to_string(&self.get(r.u32()))),
            // ts_from_token_tree
            11 => {
                let t = self.get_tree(&mut r);
                let mut v = vec![];
                for x in to_internal(t) {
                    push_tree(&mut v, x);
                }
                let h = self.ts(std::rc::Rc::new(v));
                w.u32(h);
            }
            // ts_concat_trees
            12 => {
                let mut v: Vec<Tree> = match r.u8() {
                    0 => {
                        let h = r.u32();
                        self.take(h).iter().cloned().collect()
                    }
                    _ => vec![],
                };
                let n = r.usize();
                for _ in 0..n {
                    let t = self.get_tree(&mut r);
                    for x in to_internal(t) {
                        push_tree(&mut v, x);
                    }
                }
                let h = self.ts(std::rc::Rc::new(v));
                w.u32(h);
            }
            // ts_concat_streams
            13 => {
                let mut v: Vec<Tree> = match r.u8() {
                    0 => {
                        let h = r.u32();
                        self.take(h).iter().cloned().collect()
                    }
                    _ => vec![],
                };
                let n = r.usize();
                for _ in 0..n {
                    let h = r.u32();
                    let s = self.take(h);
                    push_stream(&mut v, &s);
                }
                let h = self.ts(std::rc::Rc::new(v));
                w.u32(h);
            }
            // ts_into_trees
            14 => {
                let h = r.u32();
                let ts = self.take(h);
                let mut out = vec![];
                into_client(&ts, &mut out);
                w.usize(out.len());
                for t in out {
                    self.put_tree(&mut w, t);
                }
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
                self.saved.push(s);
                w.usize(self.saved.len() - 1);
            }
            // span_recover_proc_macro_span
            30 => {
                let s = self.saved[r.usize()];
                let h = self.span(s);
                w.u32(h);
            }
            // symbol_normalize_and_validate_ident
            _ => {
                let s = r.str().to_string();
                let mut q = W::new();
                q.u8(3);
                q.str(&s);
                let b = self.ask(&q);
                let mut a = R::new(&b);
                if a.u8() == 0 {
                    w.u8(0);
                    w.str(a.str());
                } else {
                    w.u8(1);
                }
            }
        }
        w.b
    }
}

/// Serves the compiler: says which macros there are, then expands what it asks for until it says to stop.
pub fn serve(decls: Vec<Decl>) {
    let fd: i32 = std::env::var("CONCORDE_PM_OUT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    // SAFETY: the compiler opened `fd` for this process to write its answers to.
    let out = unsafe { <std::fs::File as std::os::unix::io::FromRawFd>::from_raw_fd(fd) };
    let mut io = Io { input: std::io::stdin(), out };
    let mut w = W::new();
    w.u8(b'D');
    w.u32(decls.len() as u32);
    for d in &decls {
        w.u32(d.krate);
        w.u8(d.kind);
        w.str(d.name);
        w.u32(d.attrs.len() as u32);
        for a in d.attrs {
            w.str(a);
        }
    }
    io.send(&w);
    let mut env: Vec<(String, String)> = vec![];
    loop {
        let m = io.recv();
        let mut r = R::new(&m);
        match r.u8() {
            b'V' => {
                let n = r.u32();
                env = (0..n).map(|_| (r.str().to_string(), r.str().to_string())).collect();
            }
            b'E' => {
                let d = &decls[r.u32() as usize];
                let (def, call, mixed) = (get_sp(&mut r), get_sp(&mut r), get_sp(&mut r));
                let attr = if r.bool() { Some(get_stream(&mut r)) } else { None };
                let input = get_stream(&mut r);
                let reply = expand(&mut io, &env, d.run, [def, call, mixed], attr, input);
                io.send(&reply);
            }
            _ => return,
        }
    }
}

/// One expansion: the client run on the inputs, its answer for the compiler (`O`: the output stream or the panic's
/// message, then the diagnostics).
fn expand(io: &mut Io, env: &[(String, String)], run: bridge::RunFn, g: [Sp; 3], attr: Option<Ts>, input: Ts) -> W {
    let mut s = Server {
        io,
        env,
        streams: vec![],
        spans: vec![],
        span_ix: HashMap::new(),
        saved: vec![],
        diags: vec![],
        call_site: g[1],
        info: HashMap::new(),
    };
    let mut w = W::new();
    for x in g {
        let h = s.span(x);
        w.u32(h);
    }
    if let Some(a) = attr {
        let h = s.ts(a);
        w.u32(h);
    }
    let h = s.ts(input);
    w.u32(h);
    let out = bridge::run(run, w.b, &mut s);
    let mut r = R::new(&out);
    let mut w = W::new();
    w.u8(b'O');
    if r.u8() == 0 {
        w.u8(0);
        let ts = if r.u8() == 0 {
            let h = r.u32();
            s.take(h)
        } else {
            empty()
        };
        put_stream(&mut w, &ts);
    } else {
        w.u8(1);
        w.opt_str(r.opt_str());
    }
    w.u32(s.diags.len() as u32);
    for d in &s.diags {
        w.u8(d.level);
        w.str(&d.msg);
        w.u32(d.spans.len() as u32);
        for sp in &d.spans {
            put_sp(&mut w, *sp);
        }
    }
    w
}
