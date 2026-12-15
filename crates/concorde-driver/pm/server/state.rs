//! The server's state for one expansion: its handles (token streams, spans, saved spans), its diagnostics, and what it
//! asks the compiler. Handles are valid within the expansion, as the bridge's are.

use super::stream::{get_sp, put_sp};
use super::tokens::*;
use super::wire::{R, W};
use super::Io;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// Fast inline FxHash (`u64 * 0x517cc1b727220a95`) avoiding SipHash-1-3 and `RandomState` RNG overhead in `Cache`.
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    #[inline]
    fn mix(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            self.mix(u64::from_ne_bytes(bytes[..8].try_into().unwrap()));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            self.mix(u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.mix(b as u64);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

#[derive(Default, Clone, Copy)]
struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;
    fn build_hasher(&self) -> FxHasher {
        FxHasher(0)
    }
}

type FxMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// What the compiler says about a span (`span_info`).
#[derive(Clone)]
pub(super) struct SpanInfo {
    pub file: String,
    pub local: Option<String>,
    pub line: u32,
    pub col: u32,
    pub byte_lo: u32,
    pub byte_hi: u32,
    pub text: Option<String>,
}

pub(super) struct Diag {
    pub level: u8,
    pub msg: String,
    pub spans: Vec<Sp>,
}

/// Bridge calls by method (`with_api!`'s number) and the server's time in each (`CONCORDE_PM_LOG`, a dev aid).
#[derive(Default)]
pub(super) struct Stats {
    pub calls: [u64; 32],
    pub ns: [u64; 32],
}

/// Immutable compiler answers cached across expansions in one host process (`span_info` and `span_parent`).
pub(super) struct Cache {
    pub info: FxMap<Sp, SpanInfo>,
    pub parents: FxMap<u32, Option<Sp>>,
}

impl Cache {
    pub fn new() -> Cache {
        Cache { info: HashMap::with_hasher(FxBuildHasher), parents: HashMap::with_hasher(FxBuildHasher) }
    }
}

/// Reusable per-expansion allocations kept across invocations in `serve()` (zero `malloc`/`free` per expansion).
pub(super) struct Scratch {
    pub streams: Vec<Option<Ts>>,
    /// Recycled `1`-based stream handle slots so long macros (e.g. `Logos`) keep `streams` tiny and L1-hot.
    free_handles: Vec<u32>,
    spans: Spans,
    pub saved: Vec<Sp>,
    pub diags: Vec<Diag>,
    /// The answer to the client's last request (`bridge::Dispatch`).
    pub reply: W,
}

const UAF: &str = "proc-macro server: use-after-free in `proc_macro` handle";

impl Scratch {
    pub fn new() -> Scratch {
        Scratch {
            streams: Vec::with_capacity(256),
            free_handles: Vec::with_capacity(256),
            spans: Spans::new(),
            saved: Vec::new(),
            diags: Vec::new(),
            reply: W::with_capacity(16 << 10),
        }
    }

    pub fn reset(&mut self) {
        for slot in self.streams.drain(..) {
            if let Some(ts) = slot {
                recycle_ts(ts);
            }
        }
        self.free_handles.clear();
        self.spans.clear();
        self.saved.clear();
        self.diags.clear();
        self.reply.clear();
    }

    pub fn alloc_handle(&mut self, ts: Ts) -> u32 {
        if let Some(h) = self.free_handles.pop() {
            self.streams[(h - 1) as usize] = Some(ts);
            return h;
        }
        self.streams.push(Some(ts));
        self.streams.len() as u32
    }

    pub fn try_take_stream(&mut self, h: u32) -> Result<Ts, &'static str> {
        let ts = self.streams.get_mut((h as usize).wrapping_sub(1)).and_then(Option::take).ok_or(UAF)?;
        self.free_handles.push(h);
        Ok(ts)
    }
}

pub(super) struct Server<'a> {
    pub io: &'a mut Io,
    pub env: &'a [(String, String)],
    pub scratch: &'a mut Scratch,
    pub call_site: Sp,
    cache: &'a mut Cache,
    pub stats: Option<Box<Stats>>,
}

impl<'a> Server<'a> {
    pub fn new(
        io: &'a mut Io,
        env: &'a [(String, String)],
        cache: &'a mut Cache,
        scratch: &'a mut Scratch,
        call_site: Sp,
        log: bool,
    ) -> Server<'a> {
        Server { io, env, scratch, call_site, cache, stats: log.then(Box::default) }
    }

    pub fn ts(&mut self, ts: Ts) -> u32 {
        self.scratch.alloc_handle(ts)
    }

    pub fn take(&mut self, h: u32) -> Result<Ts, &'static str> {
        self.scratch.try_take_stream(h)
    }

    fn slot(&self, h: u32) -> Result<&Ts, &'static str> {
        self.scratch.streams.get((h as usize).wrapping_sub(1)).and_then(Option::as_ref).ok_or(UAF)
    }

    pub fn get(&self, h: u32) -> Result<Ts, &'static str> {
        self.slot(h).cloned()
    }

    pub fn get_ref(&self, h: u32) -> Result<&[Tree], &'static str> {
        self.slot(h).map(|t| t.as_slice())
    }

    pub fn span(&mut self, s: Sp) -> u32 {
        self.scratch.spans.intern(s)
    }

    pub fn sp(&self, h: u32) -> Result<Sp, &'static str> {
        self.scratch.spans.get(h)
    }

    pub fn begin_ask(&mut self, op: u8) -> &mut W {
        self.io.tx.begin_frame();
        self.io.tx.u8(b'C');
        self.io.tx.u8(op);
        &mut self.io.tx
    }

    pub fn send_ask(&mut self) -> Vec<u8> {
        self.io.send_frame();
        let mut buf = std::mem::take(&mut self.io.ask_msg);
        if !self.io.recv_into(&mut buf) {
            std::process::exit(0);
        }
        buf
    }

    pub fn recycle_ask(&mut self, buf: Vec<u8>) {
        self.io.ask_msg = buf;
    }

    /// `Span::parent`, cached per syntax context (immutable across expansions).
    pub fn parent(&mut self, s: Sp) -> Option<Sp> {
        if s.ctx == 0 {
            return None;
        }
        if let Some(&p) = self.cache.parents.get(&s.ctx) {
            return p;
        }
        put_sp(self.begin_ask(4), s);
        let b = self.send_ask();
        let p = {
            let mut r = R::new(&b);
            if r.u8() == 0 { Some(get_sp(&mut r)) } else { None }
        };
        self.recycle_ask(b);
        self.cache.parents.insert(s.ctx, p);
        p
    }

    pub fn span_info(&mut self, s: Sp) -> &SpanInfo {
        if !self.cache.info.contains_key(&s) {
            put_sp(self.begin_ask(2), s);
            let b = self.send_ask();
            let info = {
                let mut r = R::new(&b);
                SpanInfo {
                    file: r.str().to_string(),
                    local: r.opt_str().map(str::to_string),
                    line: r.u32(),
                    col: r.u32(),
                    byte_lo: r.u32(),
                    byte_hi: r.u32(),
                    text: r.opt_str().map(str::to_string),
                }
            };
            self.recycle_ask(b);
            self.cache.info.insert(s, info);
        }
        self.cache.info.get(&s).unwrap()
    }
}

/// The expansion's spans by handle (handle `h` is `all[h - 1]`), and from a span to its handle: open addressing over
/// a power-of-two table of handles (0: empty, at most half full), read and written through raw addresses (a span's
/// handle is asked for every token the client gets).
struct Spans {
    all: Vec<Sp>,
    slots: Vec<u32>,
    mask: usize,
    /// 1-entry MRU cache: consecutive tokens in `quote!`/`Logos`/`syn` almost always share the same `Sp`.
    last_sp: Sp,
    last_h: u32,
}

impl Spans {
    fn new() -> Spans {
        Spans {
            all: Vec::with_capacity(256),
            slots: vec![0; 1024],
            mask: 1023,
            last_sp: Sp { lo: 0, hi: 0, ctx: 0, file: u32::MAX },
            last_h: 0,
        }
    }

    fn clear(&mut self) {
        self.last_h = 0;
        if !self.all.is_empty() {
            self.all.clear();
            // SAFETY: `self.slots` owns `self.slots.len()` `u32`s.
            unsafe { std::ptr::write_bytes(self.slots.as_mut_ptr(), 0, self.slots.len()) };
        }
    }

    fn hash(s: Sp) -> usize {
        let a = (s.lo as u64 | (s.hi as u64) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let b = (s.ctx as u64 | (s.file as u64) << 32).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let h = a ^ b;
        (h ^ h >> 29) as usize
    }

    fn get(&self, h: u32) -> Result<Sp, &'static str> {
        if h == self.last_h && h != 0 {
            return Ok(self.last_sp);
        }
        let i = (h as usize).wrapping_sub(1);
        if i >= self.all.len() {
            return Err("proc-macro server: span handle unknown");
        }
        // SAFETY: `i` is in `all`.
        Ok(unsafe { *((self.all.as_ptr() as usize + i * std::mem::size_of::<Sp>()) as *const Sp) })
    }

    fn intern(&mut self, s: Sp) -> u32 {
        if self.last_h != 0 && self.last_sp == s {
            return self.last_h;
        }
        if (self.all.len() + 1) * 2 > self.mask + 1 {
            self.grow();
        }
        let (slots, all) = (self.slots.as_mut_ptr() as usize, self.all.as_ptr() as usize);
        let mut i = Spans::hash(s) & self.mask;
        // At most half full: an empty slot ends the walk.
        loop {
            let at = slots + i * 4;
            // SAFETY: `i <= mask`, inside `slots`; a handle in a slot is in `all`.
            let h = unsafe { *(at as *const u32) };
            let found = if h == 0 {
                self.all.push(s);
                let h = self.all.len() as u32;
                // SAFETY: as above (`slots` did not move).
                unsafe { *(at as *mut u32) = h };
                Some(h)
            } else {
                // SAFETY: as above.
                let t = unsafe { *((all + (h as usize - 1) * std::mem::size_of::<Sp>()) as *const Sp) };
                (t == s).then_some(h)
            };
            if let Some(h) = found {
                self.last_sp = s;
                self.last_h = h;
                return h;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let size = (self.mask + 1) * 2;
        self.slots = vec![0; size];
        self.mask = size - 1;
        let slots = self.slots.as_mut_ptr() as usize;
        for (k, s) in self.all.iter().enumerate() {
            let mut i = Spans::hash(*s) & self.mask;
            // SAFETY: `i <= mask`; the new table is at most a quarter full.
            unsafe {
                while *((slots + i * 4) as *const u32) != 0 {
                    i = (i + 1) & self.mask;
                }
                *((slots + i * 4) as *mut u32) = k as u32 + 1;
            }
        }
    }
}
