//! Out-of-line functions in kernels (docs/GPU-SAFETY.md, "Out-of-line calls"). On this GPU (M5 Pro, macOS 26) a kernel
//! whose out-of-line function (`__attribute__((noinline))`) writes through a `thread` reference into its caller's
//! memory sometimes gets values wrong: a word it loaded from device memory as all ones reads 0, or one of its 16-bit
//! halves does, depending on timing (the same dispatch on the same input goes wrong in some runs and not in others).
//! That made the resolver flag a `read::private::Sealed` path of the std graph private in about 1 run of 25. Inputs by
//! value or by `thread const` reference, and outputs (the thread's fuel included) in the returned value, gave exact
//! results here in every form tried.
//!
//! - `out_of_line_functions_write_no_caller_memory` (no GPU): no `noinline` function of any crate's shaders takes a
//!   `thread` (or `threadgroup`) pointer or reference that is not `const`.
//! - `calls_by_value_are_exact` (GPU): a lookup shaped like the resolver's `look_in` (a chain of containers walked
//!   depth first with a stack of 8, a binary search in each, every step charged to a `GpuFuel` whose refill is a
//!   function of its own), all inline, out of line by value, and out of line by value two calls deep, equals its CPU
//!   twin on every thread of every dispatch.
//! - `calls_through_thread_references_go_wrong` (GPU, `--ignored`): the same lookup with the fuel passed by `thread`
//!   reference, refill or lookup out of line; prints how many dispatches went wrong (1 in 6 to 1 in 60 of 64k threads
//!   each when measured) and fails if none did (the platform changed: say so in docs/GPU-SAFETY.md).
//! - `probe_form` (GPU, `--ignored`): one form, `CC_FORM` (space-separated defines, e.g. `FORM_BYVAL PRESSURE`) and
//!   `CC_N` dispatches.
//!
//! Every thread takes at most `CAP` steps and all threads of a dispatch at most the pool, which the twin's steps size:
//! at 64k threads about 2.5 ms of GPU time, 24 ms in the conservative model. Run with `--test-threads=1`.

use concorde_gpu::safety::FUEL_MSL;
use concorde_gpu::{LibrarySpec, MetalContext};
use std::path::Path;

/// The lookup in its forms (`FORM_*`): every function inline (`INLINE`); refill and lookup out of line with the fuel
/// by value and the tables by `thread const` reference (`BYVAL`, the resolver's convention), also with the key in a
/// struct the caller rewrites before every call (`ARGS_REF`) and with the three lookups in an out-of-line function of
/// their own (`DEEP`); the refill out of line taking the fuel by `thread` reference (`REF_SLOW`); the lookup out of
/// line taking it so (`REF_LOOK`). `PRESSURE` keeps 32 more values live across the lookups.
const SRC: &str = r#"
struct SF { uint bits; GpuFuel g; };
struct SL { uint status; uint res; uint vis; uint flags; };
struct STab { device const uint* keys; device const uint* vals; device const uint* viss; device const uint2* seg;
              device const uint2* gl; };

#if defined(FORM_ARGS_REF) || defined(FORM_DEEP)
#define FORM_BYVAL 1
#endif
#if defined(FORM_BYVAL)
struct SR { SF o; uint ok; };
__attribute__((noinline)) SR s_slow(SF o, uint spent) {
    SR r; r.o = o; r.ok = 1u;
    if (spent != 0u || !fuel_refill(r.o.g)) { r.o.bits |= 2u; r.ok = 0u; }
    return r;
}
inline bool s_take(thread SF& o, bool spent) {
    if (!spent && o.g.run != 0u) { o.g.run--; return true; }
    SR r = s_slow(o, spent ? 1u : 0u);
    o = r.o;
    return r.ok != 0u;
}
#else
#if defined(FORM_REF_SLOW)
__attribute__((noinline))
#else
inline
#endif
bool s_slow(thread SF& o, bool spent) {
    if (spent || !fuel_refill(o.g)) { o.bits |= 2u; return false; }
    return true;
}
inline bool s_take(thread SF& o, bool spent) {
    if (!spent && o.g.run != 0u) { o.g.run--; return true; }
    return s_slow(o, spent);
}
#endif

#if defined(FORM_DEEP)
// The keys in an array of the caller's own out-of-line frame (`s_path`).
struct SLO { SL l; SF o; };
#define LOOK_DONE(x) { SLO z; z.l = (x); z.o = o; return z; }
__attribute__((noinline)) SLO s_look(thread const STab& tb, thread const uint* ks, uint i, uint c0, SF o) {
    uint key = ks[i];
#elif defined(FORM_ARGS_REF)
// The lookup's container and key in a struct of the caller's, rewritten before every call (as the resolver's `Words`).
struct SArgs { uint c0; uint key; uint pad[14]; };
struct SLO { SL l; SF o; };
#define LOOK_DONE(x) { SLO z; z.l = (x); z.o = o; return z; }
__attribute__((noinline)) SLO s_look(thread const STab& tb, thread const SArgs& args, SF o) {
    uint c0 = args.c0, key = args.key;
#elif defined(FORM_BYVAL)
struct SLO { SL l; SF o; };
#define LOOK_DONE(x) { SLO z; z.l = (x); z.o = o; return z; }
__attribute__((noinline)) SLO s_look(thread const STab& tb, uint c0, uint key, SF o) {
#else
#define LOOK_DONE(x) return (x)
#if defined(FORM_REF_LOOK)
__attribute__((noinline))
#else
inline
#endif
SL s_look(thread const STab& tb, uint c0, uint key, thread SF& o) {
#endif
    SL ret; ret.status = 0u; ret.res = 0u; ret.vis = 0u; ret.flags = 0u;
    uint fc[8], fg[8];
    uint sp = 0u;
    fc[0] = c0; fg[0] = 0u;
    uint visited = 0u;
    for (uint f = 0u; f < 256u; f++) {
        if (!s_take(o, false)) LOOK_DONE(ret);
        uint c = fc[sp];
        if (fg[sp] == 0u) {
            if (++visited > 64u) break;
            uint2 s = tb.seg[c];
            uint lo = s.x, hi = s.y;
            for (uint b = 0u; b < 40u && lo < hi; b++) {
                if (!s_take(o, false)) break;
                uint mid = (lo + hi) >> 1;
                if (tb.keys[mid] < key) lo = mid + 1u; else hi = mid;
            }
            if (lo < s.y && tb.keys[lo] == key) {
                ret.status = 1u; ret.res = tb.vals[lo]; ret.vis = tb.viss[lo]; ret.flags = visited;
                LOOK_DONE(ret);
            }
        }
        uint2 g = tb.gl[c];
        uint nx = (fg[sp] == 0u) ? g.x : (fg[sp] == 1u ? g.y : 0xFFFFFFFFu);
        if (fg[sp] < 2u) fg[sp]++;
        if (fg[sp] <= 2u && nx != 0xFFFFFFFFu && sp + 1u < 8u) {
            sp++; fc[sp] = nx; fg[sp] = 0u;
            continue;
        }
        if (fg[sp] >= 2u) {
            if (sp == 0u) break;
            sp--;
        }
    }
    LOOK_DONE(ret);
}

#if defined(FORM_DEEP)
// The three lookups of a thread, out of line.
struct SPO { uint4 r; SF o; };
__attribute__((noinline)) SPO s_path(thread const STab& tb, uint4 qq, SF o) {
    uint ks[3];
    ks[0] = qq.y; ks[1] = qq.z; ks[2] = qq.w;
    uint c = qq.x;
    uint acc = 0u, nvis = 0u, st = 0u;
    for (uint i = 0u; i < 3u; i++) {
        SLO z = s_look(tb, ks, i, c, o);
        SL r = z.l;
        o = z.o;
        if (r.status != 1u) break;
        st++;
        acc = acc * 31u + r.res;
        if (r.vis != 0xFFFFFFFFu) nvis = nvis * 7u + r.vis + 1u;
        c = r.res & 16383u;
    }
    SPO z; z.r = uint4(st, acc, nvis, 0u); z.o = o;
    return z;
}
#endif

// q = (container, key0, key1, key2); p = (threads, cap, 0, 0). Three lookups, each in the container the one before
// found (its value modulo the containers), like the segments of a path.
kernel void cc_look(device const uint* keys [[buffer(0)]], device const uint* vals [[buffer(1)]],
                    device const uint* viss [[buffer(2)]], device const uint2* seg [[buffer(3)]],
                    device const uint2* gl [[buffer(4)]], device const uint4* q [[buffer(5)]],
                    device uint4* out [[buffer(6)]], device atomic_uint* pool [[buffer(7)]],
                    constant uint4& p [[buffer(8)]], uint t [[thread_position_in_grid]]) {
    if (t >= p.x) return;
    SF o; o.bits = 0u; o.g = fuel_begin_chunk(pool, p.y, 0u, 16u);
    STab tb = { keys, vals, viss, seg, gl };
    uint4 qq = q[t];
    uint c = qq.x;
    uint acc = 0u, nvis = 0u, st = 0u;
#if defined(PRESSURE)
#define L(i) uint l##i = qq.x * (2u * i + 1u) + qq.y * i;
    L(0) L(1) L(2) L(3) L(4) L(5) L(6) L(7) L(8) L(9) L(10) L(11) L(12) L(13) L(14) L(15)
    L(16) L(17) L(18) L(19) L(20) L(21) L(22) L(23) L(24) L(25) L(26) L(27) L(28) L(29) L(30) L(31)
#undef L
#endif
#if defined(FORM_DEEP)
    SPO pz = s_path(tb, qq, o);
    o = pz.o;
    st = pz.r.x; acc = pz.r.y; nvis = pz.r.z;
    for (uint i = 0u; i < 0u; i++) {
#else
    for (uint i = 0u; i < 3u; i++) {
#endif
        uint key = (i == 0u) ? qq.y : (i == 1u ? qq.z : qq.w);
#if defined(FORM_DEEP)
        SL r; r.status = 0u; r.res = key; r.vis = 0u; r.flags = 0u;
#elif defined(FORM_ARGS_REF)
        SArgs args;
        args.c0 = c; args.key = key;
        for (uint k = 0u; k < 14u; k++) args.pad[k] = key + k;
        SLO z = s_look(tb, args, o);
        SL r = z.l;
        o = z.o;
#elif defined(FORM_BYVAL)
        SLO z = s_look(tb, c, key, o);
        SL r = z.l;
        o = z.o;
#else
        SL r = s_look(tb, c, key, o);
#endif
        if (r.status != 1u) break;
        st++;
        acc = acc * 31u + r.res;
        if (r.vis != 0xFFFFFFFFu) nvis = nvis * 7u + r.vis + 1u;
        c = r.res & 16383u;
#if defined(PRESSURE)
#define M(i) l##i = l##i * 5u + r.res;
        M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10) M(11) M(12) M(13) M(14) M(15)
        M(16) M(17) M(18) M(19) M(20) M(21) M(22) M(23) M(24) M(25) M(26) M(27) M(28) M(29) M(30) M(31)
#undef M
#endif
    }
#if defined(PRESSURE)
#define F(i) ^ (l##i * (i + 3u))
    uint fold = 0u F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15)
        F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) F(25) F(26) F(27) F(28) F(29) F(30) F(31);
#undef F
    out[t] = uint4(st, acc, nvis, o.bits | (fold << 8));
#else
    out[t] = uint4(st, acc, nvis, o.bits);
#endif
}
"#;

const FORMS: [&str; 4] = ["FORM_INLINE", "FORM_BYVAL", "FORM_REF_SLOW", "FORM_REF_LOOK"];

#[test]
#[ignore = "a probe: CC_FORM, CC_N"]
fn probe_form() {
    let form = std::env::var("CC_FORM").unwrap();
    let n: usize = std::env::var("CC_N").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let (bad, wrong) = run(&form, 1 << 16, n);
    println!("{form}: {bad} of {n} dispatches had a wrong thread ({wrong} threads)");
}
const CAP: u32 = 4096;
const NONE: u32 = u32::MAX;
const CONTAINERS: usize = 1 << 14;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n.max(1)
    }
}

/// Containers with sorted keys, values and visibilities (mostly all ones), and up to two globs each (later containers:
/// every walk ends).
struct Tables {
    keys: Vec<u32>,
    vals: Vec<u32>,
    viss: Vec<u32>,
    seg: Vec<[u32; 2]>,
    gl: Vec<[u32; 2]>,
}

impl Tables {
    fn new(rng: &mut Rng) -> Tables {
        let mut t = Tables { keys: vec![], vals: vec![], viss: vec![], seg: vec![], gl: vec![] };
        for c in 0..CONTAINERS {
            let n = rng.below(48) as usize;
            let mut ks: Vec<u32> = (0..n).map(|_| rng.below(1 << 12)).collect();
            ks.sort_unstable();
            ks.dedup();
            let lo = t.keys.len() as u32;
            for k in ks {
                t.keys.push(k);
                t.vals.push(rng.next() | 1);
                t.viss.push(if rng.below(10) < 8 { NONE } else { rng.below(4096) });
            }
            t.seg.push([lo, t.keys.len() as u32]);
            let mut g = [NONE; 2];
            for x in g.iter_mut() {
                let d = 1 + rng.below(64) as usize;
                if rng.below(3) != 0 && c + d < CONTAINERS {
                    *x = (c + d) as u32;
                }
            }
            t.gl.push(g);
        }
        t
    }

    /// The twin of `s_look` (the pool and cap are sized so that fuel never runs out); adds its steps.
    fn look(&self, c0: u32, key: u32, steps: &mut u32) -> [u32; 4] {
        let (mut fc, mut fg) = ([0u32; 8], [0u32; 8]);
        let mut sp = 0usize;
        fc[0] = c0;
        let mut visited = 0;
        for _ in 0..256 {
            *steps += 1;
            let c = fc[sp] as usize;
            if fg[sp] == 0 {
                visited += 1;
                if visited > 64 {
                    break;
                }
                let [lo0, hi0] = self.seg[c];
                let (mut lo, mut hi) = (lo0, hi0);
                let mut b = 0;
                while b < 40 && lo < hi {
                    *steps += 1;
                    let mid = (lo + hi) >> 1;
                    if self.keys[mid as usize] < key {
                        lo = mid + 1
                    } else {
                        hi = mid
                    }
                    b += 1;
                }
                if lo < hi0 && self.keys[lo as usize] == key {
                    return [1, self.vals[lo as usize], self.viss[lo as usize], visited];
                }
            }
            let g = self.gl[c];
            let nx = match fg[sp] {
                0 => g[0],
                1 => g[1],
                _ => NONE,
            };
            if fg[sp] < 2 {
                fg[sp] += 1;
            }
            if fg[sp] <= 2 && nx != NONE && sp + 1 < 8 {
                sp += 1;
                fc[sp] = nx;
                fg[sp] = 0;
                continue;
            }
            if fg[sp] >= 2 {
                if sp == 0 {
                    break;
                }
                sp -= 1;
            }
        }
        [0, 0, 0, 0]
    }

    /// The twin of thread `q` of `cc_look` (`pressure`: with 32 more values live across the lookups), and its steps.
    fn thread(&self, q: [u32; 4], pressure: bool) -> ([u32; 4], u32) {
        let mut steps = 0;
        let mut c = q[0];
        let (mut acc, mut nvis, mut st) = (0u32, 0u32, 0u32);
        let mut l: [u32; 32] = std::array::from_fn(|i| {
            let i = i as u32;
            q[0].wrapping_mul(2 * i + 1).wrapping_add(q[1].wrapping_mul(i))
        });
        let fold = |l: &[u32; 32]| -> u32 {
            if !pressure {
                return 0;
            }
            l.iter().enumerate().fold(0u32, |f, (i, x)| f ^ x.wrapping_mul(i as u32 + 3)) << 8
        };
        for i in 0..3 {
            let r = self.look(c, q[1 + i], &mut steps);
            if r[0] != 1 {
                return ([st, acc, nvis, fold(&l)], steps);
            }
            st += 1;
            acc = acc.wrapping_mul(31).wrapping_add(r[1]);
            if r[2] != NONE {
                nvis = nvis.wrapping_mul(7).wrapping_add(r[2]).wrapping_add(1);
            }
            c = r[1] & (CONTAINERS as u32 - 1);
            for x in l.iter_mut() {
                *x = x.wrapping_mul(5).wrapping_add(r[1]);
            }
        }
        ([st, acc, nvis, fold(&l)], steps)
    }

    /// A key that the lookup from container `c` mostly finds, a few globs down.
    fn pick(&self, rng: &mut Rng, c: u32) -> u32 {
        let mut c = c;
        for _ in 0..rng.below(6) {
            let g = self.gl[c as usize][rng.below(2) as usize];
            if g == NONE {
                break;
            }
            c = g;
        }
        let [lo, hi] = self.seg[c as usize];
        if hi > lo && rng.below(8) != 0 { self.keys[(lo + rng.below(hi - lo)) as usize] } else { rng.below(1 << 12) }
    }
}

/// Runs form `form` `dispatches` times over `threads` threads; returns the dispatches with a wrong thread and the wrong
/// threads in all.
fn run(form: &str, threads: usize, dispatches: usize) -> (usize, usize) {
    let mut ctx = MetalContext::empty().unwrap();
    let defs: String = form.split_whitespace().map(|d| format!("#define {d} 1\n")).collect();
    let src = format!("#include <metal_stdlib>\nusing namespace metal;\n{defs}{FUEL_MSL}\n{SRC}");
    let src: &'static str = Box::leak(src.into_boxed_str());
    let sources: &'static [(&str, &str)] = Box::leak(vec![("call_conv", src)].into_boxed_slice());
    let label: &'static str = Box::leak(format!("call_conv_{}", form.replace(' ', "_")).into_boxed_str());
    ctx.add_libraries(&[LibrarySpec { label, sources, kernels: &["cc_look"] }]).unwrap();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let t = Tables::new(&mut rng);
    let (mut q, mut want) = (Vec::with_capacity(threads), Vec::with_capacity(threads));
    let (mut pool, mut most) = (0u64, 0u32);
    for _ in 0..threads {
        // Each later key is picked under the container the lookups before lead to.
        let c0 = rng.below(CONTAINERS as u32);
        let mut qq = [c0, t.pick(&mut rng, c0), 0, 0];
        let mut s = 0;
        let c1 = t.look(c0, qq[1], &mut s)[1] & (CONTAINERS as u32 - 1);
        qq[2] = t.pick(&mut rng, c1);
        let c2 = t.look(c1, qq[2], &mut s)[1] & (CONTAINERS as u32 - 1);
        qq[3] = t.pick(&mut rng, c2);
        let (w, steps) = t.thread(qq, form.contains("PRESSURE"));
        q.push(qq);
        want.push(w);
        pool += concorde_gpu::safety::prepaid(steps as u64, 16, u64::MAX);
        most = most.max(steps);
    }
    assert!(most < CAP, "a thread takes {most} steps, over the cap");
    // Twice what the threads prepay: no thread runs out.
    let pool = u32::try_from(2 * pool).unwrap();
    let keys = ctx.upload_slice(&t.keys).unwrap();
    let vals = ctx.upload_slice(&t.vals).unwrap();
    let viss = ctx.upload_slice(&t.viss).unwrap();
    let seg = ctx.upload_slice(&t.seg).unwrap();
    let gl = ctx.upload_slice(&t.gl).unwrap();
    let qb = ctx.upload_slice(&q).unwrap();
    let out = ctx.alloc_buffer::<[u32; 4]>(threads).unwrap();
    let mut pw = ctx.alloc_buffer::<u32>(1).unwrap();
    let (mut bad, mut wrong) = (0, 0);
    for _ in 0..dispatches {
        pw.as_mut_slice()[0] = pool;
        let b = ctx.begin_batch().unwrap();
        b.bind_pipeline(ctx.pipeline("cc_look"));
        b.set_buffer(0, &keys);
        b.set_buffer(1, &vals);
        b.set_buffer(2, &viss);
        b.set_buffer(3, &seg);
        b.set_buffer(4, &gl);
        b.set_buffer(5, &qb);
        b.set_buffer(6, &out);
        b.set_buffer(7, &pw);
        b.set_bytes(8, &[threads as u32, CAP, 0, 0]);
        b.dispatch_threads(threads, 256);
        b.commit_and_wait().unwrap();
        let got = out.as_slice();
        let n = (0..threads).filter(|&i| got[i] != want[i]).count();
        if n > 0 {
            bad += 1;
            wrong += n;
        }
    }
    (bad, wrong)
}

#[test]
fn calls_by_value_are_exact() {
    for form in [FORMS[0], FORMS[1], "FORM_DEEP"] {
        let (bad, wrong) = run(form, 1 << 16, 64);
        assert_eq!((bad, wrong), (0, 0), "{form}: {bad} of 64 dispatches had {wrong} wrong threads");
    }
}

#[test]
#[ignore = "a probe of the platform: the forbidden forms go wrong now and then"]
fn calls_through_thread_references_go_wrong() {
    let n = 300;
    for form in FORMS {
        let (bad, wrong) = run(form, 1 << 16, n);
        println!("{form}: {bad} of {n} dispatches had a wrong thread ({wrong} threads)");
        if form.starts_with("FORM_REF") {
            assert!(
                bad > 0,
                "{form} gave exact results: the platform changed (docs/GPU-SAFETY.md, \"Out-of-line calls\")"
            );
        } else {
            assert_eq!(bad, 0, "{form}");
        }
    }
}

/// Strips `//` line comments, `/* ... */` block comments, and preprocessor directive lines (`#...` including `\`
/// line continuations) while preserving whitespace structure.
fn strip_comments_and_preproc(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0;
    let mut line_start = true;
    while i < n {
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < n && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(n);
            continue;
        }
        if line_start && bytes[i] == b'#' {
            while i < n {
                if bytes[i] == b'\\' && i + 1 < n && bytes[i + 1] == b'\n' {
                    out.push('\n');
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                    i += 1;
                    break;
                }
                i += 1;
            }
            line_start = true;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        if ch == '\n' {
            line_start = true;
        } else if !ch.is_ascii_whitespace() {
            line_start = false;
        }
        i += ch.len_utf8();
    }
    out
}

/// Collect object-like `#define <NAME> ...` macros whose replacement contains `always_inline` (and not `noinline`),
/// such as `#define TY_INLINE __attribute__((always_inline)) inline`.
fn collect_always_inline_macros(sources: &[&str]) -> Vec<String> {
    let mut macros = vec![];
    for src in sources {
        for line in src.lines() {
            let t = line.trim_start();
            let Some(rest) = t.strip_prefix("#define") else { continue };
            if !rest.starts_with(|c: char| c.is_ascii_whitespace()) {
                continue;
            }
            let rest = rest.trim_start();
            let name_len = rest.bytes().take_while(|b| b.is_ascii_alphanumeric() || *b == b'_').count();
            if name_len == 0 {
                continue;
            }
            let (name, body) = rest.split_at(name_len);
            // Skip function-like macros (`#define FOO(...)`).
            if body.starts_with('(') {
                continue;
            }
            if body.contains("always_inline") && !body.contains("noinline") && !macros.iter().any(|m| m == name) {
                macros.push(name.to_string());
            }
        }
    }
    macros
}

/// Checks every function definition in `src` (not `kernel` and not `__attribute__((always_inline))`) for parameters
/// that are a mutable `thread` or `threadgroup` pointer (`*`) or reference (`&`) without `const`.
///
/// On Apple Silicon GPUs (M1–M5), any function the Metal compiler chooses NOT to inline (including plain `inline`
/// helpers without `__attribute__((always_inline))` as well as `__attribute__((noinline))` functions) can corrupt
/// caller stack slots when writing through a `thread`/`threadgroup` pointer or reference.
fn mutable_refs(src: &str, always_inline_macros: &[String]) -> Vec<(String, String)> {
    let clean = strip_comments_and_preproc(src);
    let bytes = clean.as_bytes();
    let n = bytes.len();
    let mut out = vec![];
    let mut brace_depth = 0usize;
    let mut stmt_start = 0usize;
    let mut i = 0usize;
    while i < n {
        match bytes[i] {
            b'{' => {
                if brace_depth == 0 {
                    let header = clean[stmt_start..i].trim();
                    if let Some(close) = header.rfind(')') {
                        // Find matching '(' for the parameter list ending at `close`.
                        let mut depth = 0i32;
                        let mut open = None;
                        for (j, ch) in header[..=close].char_indices().rev() {
                            match ch {
                                ')' => depth += 1,
                                '(' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        open = Some(j);
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(open) = open {
                            let prefix = header[..open].trim();
                            let params = &header[open + 1..close];
                            let is_always_inline = prefix.contains("always_inline")
                                || always_inline_macros.iter().any(|m| {
                                    prefix
                                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                                        .any(|w| w == m)
                                });
                            let is_kernel = prefix.split_whitespace().any(|w| w == "kernel");
                            let name = prefix
                                .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                                .rfind(|s| !s.is_empty())
                                .unwrap_or("?");
                            let is_control_or_type = matches!(
                                name,
                                "if" | "for" | "while" | "switch" | "struct" | "union" | "enum" | "namespace"
                            );
                            if !is_always_inline && !is_kernel && !is_control_or_type {
                                for p in params.split(',') {
                                    let words: Vec<&str> = p.split_whitespace().collect();
                                    let space = words.iter().position(|w| *w == "thread" || *w == "threadgroup");
                                    let by_ref = p.contains('&') || p.contains('*');
                                    if let Some(s) = space
                                        && by_ref
                                        && !words[..s].contains(&"const")
                                        && words.get(s + 1) != Some(&"const")
                                    {
                                        out.push((
                                            name.to_string(),
                                            p.split_whitespace().collect::<Vec<_>>().join(" "),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                if brace_depth == 0 {
                    stmt_start = i + 1;
                }
                i += 1;
            }
            b';' if brace_depth == 0 => {
                stmt_start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

#[test]
fn out_of_line_functions_write_no_caller_memory() {
    // The checker itself: catches both `noinline` AND plain `inline` (or unannotated) functions without `always_inline`.
    let bad_noinline = "__attribute__((noinline)) uint f(thread const Tab& t, thread RFuel& o, uint x) { return 0; }";
    assert_eq!(mutable_refs(bad_noinline, &[]), vec![("f".to_string(), "thread RFuel& o".to_string())]);
    let bad_plain_inline = "inline void g(thread uint& out, threadgroup uint* tg) { out = tg[0]; }";
    assert_eq!(
        mutable_refs(bad_plain_inline, &[]),
        vec![("g".to_string(), "thread uint& out".to_string()), ("g".to_string(), "threadgroup uint* tg".to_string())]
    );
    let ok = "#define MY_INLINE __attribute__((always_inline)) inline\n\
              __attribute__((noinline)) F f(thread const Tab& t, const thread uint* sw, device uint* d, RFuel o) {}\n\
              __attribute__((always_inline)) inline void h(thread uint& out, threadgroup uint* tg) { out = tg[0]; }\n\
              MY_INLINE void h2(thread uint& out) { out = 1; }\n\
              kernel void k(threadgroup uint* scratch [[threadgroup(0)]]) {}";
    let ok_macros = collect_always_inline_macros(&[ok]);
    assert!(mutable_refs(ok, &ok_macros).is_empty(), "{:?}", mutable_refs(ok, &ok_macros));

    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = 0;
    let mut found = vec![];
    for c in std::fs::read_dir(crates).unwrap() {
        let dir = c.unwrap().path().join("shaders");
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut crate_shaders = vec![];
        for e in entries {
            let p = e.unwrap().path();
            if !matches!(p.extension().and_then(|x| x.to_str()), Some("metal" | "h")) {
                continue;
            }
            files += 1;
            let src = std::fs::read_to_string(&p).unwrap();
            crate_shaders.push((p, src));
        }
        let srcs: Vec<&str> = crate_shaders.iter().map(|(_, s)| s.as_str()).collect();
        let macros = collect_always_inline_macros(&srcs);
        for (p, src) in &crate_shaders {
            for (f, param) in mutable_refs(src, &macros) {
                found.push(format!("{}: {f}({param})", p.display()));
            }
        }
    }
    assert!(files > 50, "only {files} shader files found under {}", crates.display());
    assert!(
        found.is_empty(),
        "non-always_inline functions that write caller thread/threadgroup memory:\n{}",
        found.join("\n")
    );
}
