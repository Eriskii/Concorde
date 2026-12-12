//! Fragment rules that libc and gimli depend on, in both interpreters (the Rust matcher, and the Metal kernels on the
//! same few invocations):
//! - `$v:vis` may begin only where rustc's `nonterminal_may_begin_with` allows it (`,`, an identifier, a type), so a
//!   repetition in front of it is not ambiguous: libc's `s!` (`$(#[$attr:meta])* $pub:vis $t:ident ..`);
//! - an `extern "C" { .. }` block is an `item` (libc's `cfg_if!` takes `$($it:item)*`);
//! - a glued `<<` is a shift in an `expr`, not the start of a qualified path (`DW_CFA_offset = 0x02 << 6`).
mod support;
use concorde_expand::expand::{ExpandCaps, expand_rules_caps};
use concorde_expand::gpu::{self, GpuCaps, GpuExpander, RuleJob};
use concorde_expand::isa::*;
use concorde_expand::matcher::MatchScratch;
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
