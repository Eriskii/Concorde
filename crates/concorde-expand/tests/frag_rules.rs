//! Fragment rules that libc and gimli depend on, in both interpreters (the Rust matcher, and the Metal kernels on the
//! same few invocations):
//! - `$v:vis` may begin only where rustc's `nonterminal_may_begin_with` allows it (`,`, an identifier, a type), so a
//!   repetition in front of it is not ambiguous: libc's `s!` (`$(#[$attr:meta])* $pub:vis $t:ident ..`);
//! - an `extern "C" { .. }` block is an `item` (libc's `cfg_if!` takes `$($it:item)*`);
//! - a glued `<<` is a shift in an `expr`, not the start of a qualified path (`DW_CFA_offset = 0x02 << 6`);
//! - tests/ui `macros/stringify.rs`: `;` is a `stmt`, the `guard` fragment (`macro_guard_matcher`), attributes inside an
//!   `expr` (`#[a] 1 + #[b] 2`), `&raw const x`, `do yeet x`, and an empty `vis` passed to another macro;
//! - an interpolated `expr` is a `literal` only when it can begin with one (anyhow), and a `ty` before `<` keeps its
//!   invisible group (rand);
//! - an interpolated `expr` right after a complete operand starts another expression, never a call's arguments (rand's
//!   `impl_fill_arrays!(!div $n / 2, ..)`).
mod support;
use concorde_expand::expand::{ExpandCaps, expand_rules, expand_rules_caps};
use concorde_expand::gpu::{self, GpuCaps, GpuExpander, RuleJob};
use concorde_expand::isa::*;
use concorde_expand::matcher::{MatchCaps, MatchScratch};
use concorde_expand::tok::*;
use concorde_gpu::MetalContext;
use support::*;

const CASES: &[(&str, &str, bool)] = &[
    ("($(#[$a:meta])* $v:vis $i:ident)", "#[x] pub a", true),
    ("($( $(#[$a:meta])* $v:vis $i:ident )*)", "#[x] a #[y(z)] pub(crate) b", true),
    ("($( $(@ $a:ident)* $v:vis $i:ident )*)", "@x pub a", true),
    ("($v:vis fn)", "fn", true),
    ("($v:vis , $i:ident)", ", a", true),
    // `#` cannot begin a visibility, so the empty one is not tried in front of it (rustc rejects this too).
    ("($v:vis # $i:ident)", "# a", false),
    ("($i:item)", "extern \"C\" { pub fn f(); }", true),
    ("($($i:item)*)", "#[link(name = \"m\")] unsafe extern \"C\" { fn f(); } extern { } extern \"C\" fn g() {}", true),
    ("($($n:ident = $v:expr),+ $(,)?)", "A = 0x01 << 6, B = a << b, C = x <<= 2, D = <T>::X << 1,", true),
    ("($s:stmt)", ";", true),
    ("($a:stmt, $b:stmt)", "; , let x = 1", true),
    ("($g:guard)", "if let Some(x) = Some(Some(1)) && let Some(y) = x && y == 1", true),
    ("($p:pat $g:guard => $e:expr)", "Some(x) if x > (2, 3).0 => 1", true),
    ("($g:guard)", "if", false),
    ("($g:guard)", "x", false),
    ("($e:expr)", "#[a] 1 + #[b] 2", true),
    ("($e:expr)", "#[a] { #![b] 0 }", true),
    ("($e:expr)", "&raw const x", true),
    ("($e:expr, $f:expr)", "&raw mut x, &raw", true),
    ("($e:expr)", "do yeet 0", true),
];

fn lab() -> Lab {
    let mut src = String::new();
    for (i, (m, c, _)) in CASES.iter().enumerate() {
        src += &format!("macro_rules! m{i} {{ {m} => {{ ok }}; }} m{i}!({c});\n");
    }
    Lab::new(&src)
}

#[test]
fn fragments_follow_rustc() {
    let mut lab = lab();
    for (r, (m, c, want)) in lab.expand_all().iter().zip(CASES) {
        assert_eq!(r.is_ok(), *want, "{m} on `{c}`: {r:?}");
    }
}

/// The Metal matcher agrees with the Rust one on these invocations (tiny input: the first GPU run of the changed
/// recognizers, GPU safety rule 0).
#[test]
fn fragments_gpu_equal_cpu() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let lab = lab();
    let jobs: Vec<RuleJob> = lab
        .calls
        .iter()
        .map(|(name, lo, hi)| RuleJob { macro_id: lab.names[name], args: (*lo as u32, *hi as u32) })
        .collect();
    let bases: Vec<u32> = (0..jobs.len() as u32).map(|n| 1 + n * 4).collect();
    let caps = GpuCaps::default();
    let mut cpu_toks = lab.toks.clone();
    let mut scr = MatchScratch::new(gpu::match_caps(&caps));
    let ecaps = ExpandCaps { tab: caps.tab_cap, ops: caps.op_cap };
    let cpu: Vec<bool> = jobs
        .iter()
        .zip(&bases)
        .map(|(j, &b)| {
            let args = (j.args.0 as usize, j.args.1 as usize);
            expand_rules_caps(&lab.prog, j.macro_id, &mut cpu_toks, &lab.src, args, b, &mut scr, ecaps).is_ok()
        })
        .collect();
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("v{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let mut g = GpuExpander::new(&mctx, caps, lab.toks.len() + 4096).unwrap();
    g.sync_program(&lab.prog).unwrap();
    g.sync_tokens(&lab.toks, &lab.src).unwrap();
    let mut gpu_toks = lab.toks.clone();
    let res = g.expand(&jobs, &bases, &mut gpu_toks, true).unwrap();
    let got: Vec<bool> = res.iter().map(|r| r.status == PS_OK).collect();
    assert_eq!(got, cpu);
    assert_eq!(cpu, CASES.iter().map(|c| c.2).collect::<Vec<_>>());
}

/// An empty `vis` substituted before a closing delimiter is an empty invisible group, which another macro's `$v:vis`
/// matches (rustc: `macro_rules! inherited_vis { ($vis:vis struct) => { vis!($vis) }; }`); before anything else it
/// is nothing, as the parser wants it.
const VIS: &str = "macro_rules! outer { ($v:vis struct) => { inner!($v) x!($v fn) }; } \
                   macro_rules! inner { ($v:vis) => { ok }; } outer!(struct); outer!(pub(crate) struct);";

fn vis_outputs(lab: &mut Lab) -> Vec<(usize, usize)> {
    let mut scr = MatchScratch::new(MatchCaps::default());
    let calls = lab.calls.clone();
    calls
        .iter()
        .enumerate()
        .map(|(n, (name, lo, hi))| {
            let m = lab.names[name];
            let e = expand_rules(&lab.prog, m, &mut lab.toks, &lab.src, (*lo, *hi), 1 + 4 * n as u32, &mut scr)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            (e.lo, e.hi)
        })
        .collect()
}

#[test]
fn empty_vis_is_an_invisible_group_before_a_close() {
    let mut lab = Lab::new(VIS);
    let outs = vis_outputs(&mut lab);
    let t = &lab.toks;
    // `inner ! ( <(> <)> ) x ! ( fn )`, then `inner ! ( pub ( crate ) ) x ! ( pub ( crate ) fn )`.
    let (lo, hi) = outs[0];
    assert_eq!(hi - lo, 11, "{}", lab.pretty(lo, hi));
    for (j, want) in [(lo + 3, kind::OPEN_PAREN), (lo + 4, kind::CLOSE_PAREN)] {
        assert_eq!((t.kind[j], t.flags[j] & F_INVIS != 0), (want, true));
    }
    assert_eq!(t.kind[lo + 9], kind::IDENT, "nothing before `fn`");
    assert_eq!(outs[1].1 - outs[1].0, 17, "{}", lab.pretty(outs[1].0, outs[1].1));
    // `inner!` matches both arguments.
    let inner = lab.names["inner"];
    let mut scr = MatchScratch::new(MatchCaps::default());
    for &(lo, _) in &outs {
        let close = group_end(&lab.toks.view(), lo + 2, lab.toks.len());
        let r = expand_rules(&lab.prog, inner, &mut lab.toks, &lab.src, (lo + 3, close), 100, &mut scr);
        assert!(r.is_ok(), "{:?}", r.err());
    }
}

/// The Metal transcriber writes the same tokens (tiny input, GPU safety rule 0).
#[test]
fn empty_vis_gpu_equal_cpu() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let mut lab = Lab::new(VIS);
    let jobs: Vec<RuleJob> = lab
        .calls
        .iter()
        .map(|(name, lo, hi)| RuleJob { macro_id: lab.names[name], args: (*lo as u32, *hi as u32) })
        .collect();
    let bases: Vec<u32> = (0..jobs.len() as u32).map(|n| 1 + n * 4).collect();
    let caps = GpuCaps::default();
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("v{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let mut g = GpuExpander::new(&mctx, caps, lab.toks.len() + 4096).unwrap();
    g.sync_program(&lab.prog).unwrap();
    g.sync_tokens(&lab.toks, &lab.src).unwrap();
    let mut gpu_toks = lab.toks.clone();
    let res = g.expand(&jobs, &bases, &mut gpu_toks, true).unwrap();
    let cpu = vis_outputs(&mut lab);
    for (r, &(lo, hi)) in res.iter().zip(&cpu) {
        assert_eq!(r.status, PS_OK);
        let (a, n) = (r.out_lo as usize, r.n_tok as usize);
        assert_eq!(n, hi - lo);
        for k in 0..n {
            let (c, gg) = (lo + k, a + k);
            assert_eq!(
                (gpu_toks.kind[gg], gpu_toks.flags[gg], gpu_toks.aux[gg], gpu_toks.ctx[gg]),
                (lab.toks.kind[c], lab.toks.flags[c], lab.toks.aux[c], lab.toks.ctx[c]),
                "token {k}"
            );
        }
    }
}

/// An interpolated `expr` matches a `literal` fragment only when its first token can begin one (rustc's
/// `can_begin_literal_maybe_minus` of the metavariable: anyhow's `__anyhow!` has a `$msg:literal` arm before
/// `$err:expr`), and a `ty` followed by `<` keeps its invisible group (`1 as $t << n`, rand's `float.rs`).
const LIT: &str = "macro_rules! outer { ($e:expr) => { inner!($e) }; } \
                   macro_rules! inner { ($l:literal) => { lit }; ($e:expr) => { expr }; } \
                   macro_rules! sh { ($t:ty) => { 1 as $t << 2 }; } \
                   outer!(1); outer!(-2); outer!(S { a: 1 }); outer!(x + 1); outer!(\"s\"); outer!(-x); \
                   sh!(u32); sh!(Vec<u8>);";

/// The `inner!` invocations the `outer!` calls of `LIT` wrote: (args lo, args hi).
fn lit_inner_args(lab: &mut Lab) -> Vec<(usize, usize)> {
    let outs = vis_outputs(lab);
    let n = lab.calls.iter().filter(|c| c.0 == "outer").count();
    outs[..n].iter().map(|&(lo, _)| (lo + 3, group_end(&lab.toks.view(), lo + 2, lab.toks.len()))).collect()
}

#[test]
fn interpolated_literals_and_types_follow_rustc() {
    let mut lab = Lab::new(LIT);
    let args = lit_inner_args(&mut lab);
    let inner = lab.names["inner"];
    let mut scr = MatchScratch::new(MatchCaps::default());
    let mut arms = vec![];
    for &(lo, hi) in &args {
        let e = expand_rules(&lab.prog, inner, &mut lab.toks, &lab.src, (lo, hi), 200, &mut scr).unwrap();
        arms.push(lab.pretty(e.lo, e.hi));
    }
    assert_eq!(arms, ["lit", "lit", "expr", "expr", "lit", "lit"]);
    // `sh!(u32)`: `1 as <(> u32 <)> < < 2`.
    let outs = vis_outputs(&mut lab);
    let (lo, hi) = outs[outs.len() - 2];
    assert_eq!(hi - lo, 8, "{}", lab.pretty(lo, hi));
    let t = &lab.toks;
    assert!(t.kind[lo + 2] == kind::OPEN_PAREN && t.flags[lo + 2] & F_INVIS != 0);
    assert!(t.kind[lo + 4] == kind::CLOSE_PAREN && t.flags[lo + 4] & F_INVIS != 0);
}

/// The Metal matcher and transcriber agree (tiny input, GPU safety rule 0).
#[test]
fn interpolated_literals_and_types_gpu_equal_cpu() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let mut lab = Lab::new(LIT);
    let cpu_outs = vis_outputs(&mut lab);
    let args = lit_inner_args(&mut lab);
    let inner = lab.names["inner"];
    let mut jobs: Vec<RuleJob> = lab
        .calls
        .iter()
        .map(|(name, lo, hi)| RuleJob { macro_id: lab.names[name], args: (*lo as u32, *hi as u32) })
        .collect();
    let first_inner = jobs.len();
    jobs.extend(args.iter().map(|&(lo, hi)| RuleJob { macro_id: inner, args: (lo as u32, hi as u32) }));
    let bases: Vec<u32> = (0..jobs.len() as u32).map(|n| 1 + n * 4).collect();
    // CPU reference of the `inner!` calls, on a copy of the tokens.
    let mut scr = MatchScratch::new(gpu::match_caps(&GpuCaps::default()));
    let mut cpu_toks = lab.toks.clone();
    let caps = GpuCaps::default();
    let ecaps = ExpandCaps { tab: caps.tab_cap, ops: caps.op_cap };
    let cpu_inner: Vec<(usize, usize)> = args
        .iter()
        .enumerate()
        .map(|(k, &a)| {
            let b = bases[first_inner + k];
            expand_rules_caps(&lab.prog, inner, &mut cpu_toks, &lab.src, a, b, &mut scr, ecaps).unwrap()
        })
        .map(|e| (e.lo, e.hi))
        .collect();
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("v{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let mut g = GpuExpander::new(&mctx, caps, lab.toks.len() + 4096).unwrap();
    g.sync_program(&lab.prog).unwrap();
    g.sync_tokens(&lab.toks, &lab.src).unwrap();
    let mut gpu_toks = lab.toks.clone();
    let res = g.expand(&jobs, &bases, &mut gpu_toks, true).unwrap();
    let want: Vec<(usize, usize, &Toks)> = cpu_outs
        .iter()
        .map(|&(lo, hi)| (lo, hi, &lab.toks))
        .chain(cpu_inner.iter().map(|&(lo, hi)| (lo, hi, &cpu_toks)))
        .collect();
    for (j, (r, &(lo, hi, t))) in res.iter().zip(&want).enumerate() {
        assert_eq!(r.status, PS_OK, "job {j}");
        let (a, n) = (r.out_lo as usize, r.n_tok as usize);
        assert_eq!(n, hi - lo, "job {j}");
        for k in 0..n {
            let (c, gg) = (lo + k, a + k);
            assert_eq!(
                (gpu_toks.kind[gg], gpu_toks.flags[gg], gpu_toks.aux[gg]),
                (t.kind[c], t.flags[c], t.aux[c]),
                "job {j} token {k}"
            );
        }
    }
}

/// The empty invisible group another macro's `$v:vis` matched is empty again when that macro substitutes it before an
/// item (pin-project-lite forwards a private struct's `$vis` into `$proj_vis fn project`), and a new group before a
/// closing delimiter.
const FWD: &str = "macro_rules! outer { ($v:vis struct) => { inner!([$v] fn) }; } \
                   macro_rules! inner { ([$v:vis] fn) => { $v fn f() {} again!([$v]) }; } outer!(struct);";

/// `outer!`'s output and the arguments of the `inner!` call in it.
fn fwd_inner_args(lab: &mut Lab) -> (u32, (usize, usize)) {
    let outs = vis_outputs(lab);
    let (lo, _) = outs[0];
    // `inner ! ( [ <(> <)> ] fn )`
    let close = group_end(&lab.toks.view(), lo + 2, lab.toks.len());
    (lab.names["inner"], (lo + 3, close))
}

#[test]
fn forwarded_empty_vis_is_nothing_before_an_item() {
    let mut lab = Lab::new(FWD);
    let (inner, args) = fwd_inner_args(&mut lab);
    let mut scr = MatchScratch::new(MatchCaps::default());
    let e = expand_rules(&lab.prog, inner, &mut lab.toks, &lab.src, args, 100, &mut scr).expect("inner! matches");
    let t = &lab.toks;
    // `fn f ( ) { } again ! ( [ <(> <)> ] )`
    assert_eq!(e.hi - e.lo, 14, "{}", lab.pretty(e.lo, e.hi));
    assert_eq!((t.kind[e.lo], t.aux[e.lo]), (kind::IDENT, concorde_lex::sym::KW_FN), "{}", lab.pretty(e.lo, e.hi));
    for (j, want) in [(e.lo + 10, kind::OPEN_PAREN), (e.lo + 11, kind::CLOSE_PAREN)] {
        assert_eq!((t.kind[j], t.flags[j] & F_INVIS != 0), (want, true), "{}", lab.pretty(e.lo, e.hi));
    }
}

/// The Metal transcriber drops the forwarded group too (tiny input, GPU safety rule 0).
#[test]
fn forwarded_empty_vis_gpu_equal_cpu() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let mut lab = Lab::new(FWD);
    let (inner, args) = fwd_inner_args(&mut lab);
    let caps = GpuCaps::default();
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("f{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let mut g = GpuExpander::new(&mctx, caps, lab.toks.len() + 4096).unwrap();
    g.sync_program(&lab.prog).unwrap();
    g.sync_tokens(&lab.toks, &lab.src).unwrap();
    let jobs = [RuleJob { macro_id: inner, args: (args.0 as u32, args.1 as u32) }];
    let mut gpu_toks = lab.toks.clone();
    let res = g.expand(&jobs, &[100], &mut gpu_toks, true).unwrap();
    let mut scr = MatchScratch::new(MatchCaps::default());
    let e = expand_rules(&lab.prog, inner, &mut lab.toks, &lab.src, args, 100, &mut scr).unwrap();
    assert_eq!(res[0].status, PS_OK);
    let (a, n) = (res[0].out_lo as usize, res[0].n_tok as usize);
    assert_eq!(n, e.hi - e.lo);
    for k in 0..n {
        let (c, gg) = (e.lo + k, a + k);
        assert_eq!(
            (gpu_toks.kind[gg], gpu_toks.flags[gg], gpu_toks.aux[gg], gpu_toks.ctx[gg]),
            (lab.toks.kind[c], lab.toks.flags[c], lab.toks.aux[c], lab.toks.ctx[c]),
            "token {k}"
        );
    }
}

/// An interpolated `expr` right after a complete operand starts another expression (rustc's parser takes no invisible
/// delimiter for a call's parentheses): rand's `impl_fill_arrays!(!div $n / 2, ..)` passes `!div <$n> / 2`, which the
/// `($e:expr)` arm does not match (its `$e` is `!div`, then a group), so the `(!div $e:expr)` arm takes it.
const DIV: &str = "macro_rules! outer { ($e:expr) => { inner!(!div $e / 2) }; } \
                   macro_rules! inner { ($e:expr) => { one }; (!div $e:expr) => { div }; } \
                   outer!(64); outer!(x + 1);";

/// The `inner!` invocations the `outer!` calls of `DIV` wrote: (args lo, args hi).
fn div_inner_args(lab: &mut Lab) -> Vec<(usize, usize)> {
    let outs = vis_outputs(lab);
    outs.iter().map(|&(lo, _)| (lo + 3, group_end(&lab.toks.view(), lo + 2, lab.toks.len()))).collect()
}

#[test]
fn interpolated_expr_after_an_operand_starts_another() {
    let mut lab = Lab::new(DIV);
    let args = div_inner_args(&mut lab);
    let inner = lab.names["inner"];
    let mut scr = MatchScratch::new(MatchCaps::default());
    let mut arms = vec![];
    for &(lo, hi) in &args {
        let e = expand_rules(&lab.prog, inner, &mut lab.toks, &lab.src, (lo, hi), 200, &mut scr).unwrap();
        arms.push(lab.pretty(e.lo, e.hi));
    }
    assert_eq!(arms, ["div", "div"]);
}

/// The Metal matcher agrees (tiny input, GPU safety rule 0).
#[test]
fn interpolated_expr_after_an_operand_gpu_equal_cpu() {
    if let Err(e) = concorde_gpu::safety::unbounded("the GPU macro expander") {
        eprintln!("skipping: {e}");
        return;
    }
    let mut lab = Lab::new(DIV);
    let args = div_inner_args(&mut lab);
    let inner = lab.names["inner"];
    let jobs: Vec<RuleJob> =
        args.iter().map(|&(lo, hi)| RuleJob { macro_id: inner, args: (lo as u32, hi as u32) }).collect();
    let bases: Vec<u32> = (0..jobs.len() as u32).map(|n| 1 + n * 4).collect();
    let caps = GpuCaps::default();
    let ecaps = ExpandCaps { tab: caps.tab_cap, ops: caps.op_cap };
    let mut scr = MatchScratch::new(gpu::match_caps(&caps));
    let mut cpu_toks = lab.toks.clone();
    let cpu: Vec<(usize, usize)> = args
        .iter()
        .zip(&bases)
        .map(|(&a, &b)| expand_rules_caps(&lab.prog, inner, &mut cpu_toks, &lab.src, a, b, &mut scr, ecaps).unwrap())
        .map(|e| (e.lo, e.hi))
        .collect();
    let mut mctx = MetalContext::empty().unwrap();
    mctx.set_source_salt(Some(format!("v{}", std::process::id())));
    gpu::register(&mut mctx).unwrap();
    let mut g = GpuExpander::new(&mctx, caps, lab.toks.len() + 4096).unwrap();
    g.sync_program(&lab.prog).unwrap();
    g.sync_tokens(&lab.toks, &lab.src).unwrap();
    let mut gpu_toks = lab.toks.clone();
    let res = g.expand(&jobs, &bases, &mut gpu_toks, true).unwrap();
    for (j, (r, &(lo, hi))) in res.iter().zip(&cpu).enumerate() {
        assert_eq!(r.status, PS_OK, "job {j}");
        let (a, n) = (r.out_lo as usize, r.n_tok as usize);
        assert_eq!(n, hi - lo, "job {j}");
        for k in 0..n {
            assert_eq!(
                (gpu_toks.kind[a + k], gpu_toks.flags[a + k], gpu_toks.aux[a + k]),
                (cpu_toks.kind[lo + k], cpu_toks.flags[lo + k], cpu_toks.aux[lo + k]),
                "job {j} token {k}"
            );
        }
    }
}
