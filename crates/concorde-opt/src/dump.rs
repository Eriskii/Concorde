//! Readable text form of [`SsaFn`] for debugging: `CONCORDE_OPT_DUMP=<substring of a function name>` prints every
//! matching function after each stage of the post-inline pipeline to stderr (`lib.rs` calls [`stage`]).
//! `CONCORDE_OPT_DUMP=1` prints after every pass instead, the functions that `CONCORDE_OPT_FN` names (`check.rs`).

use std::fmt::Write;
use std::sync::OnceLock;

use crate::ir::{CallTarget, Inst, SsaFn, Terminator};

pub fn wanted() -> Option<&'static str> {
    static WANT: OnceLock<Option<String>> = OnceLock::new();
    WANT.get_or_init(|| std::env::var("CONCORDE_OPT_DUMP").ok().filter(|s| !s.is_empty() && s != "1")).as_deref()
}

/// Prints `f` under the heading `what` when `CONCORDE_OPT_DUMP` names it.
#[inline]
pub fn stage(f: &SsaFn, what: &str) {
    if let Some(w) = wanted()
        && f.name.contains(w)
    {
        eprintln!("== {what}\n{}", text(f));
    }
}

/// [`stage`] for every function of the module.
pub fn all(fns: &[Option<SsaFn>], what: &str) {
    if wanted().is_some() {
        fns.iter().flatten().for_each(|f| stage(f, what));
    }
}

/// The whole function as text: one block per paragraph, `vN` for values, `sN` for slots.
pub fn text(f: &SsaFn) -> String {
    let mut o = format!("fn {} ({})\n", f.func_id, f.name);
    for (i, s) in f.slots.iter().enumerate().filter(|(_, s)| !s.dead) {
        let _ = writeln!(o, "  s{i}: {} bytes align {}{}", s.size, s.align, if s.escaped { " escaped" } else { "" });
    }
    let preds = f.preds();
    for &b in &f.rpo() {
        let blk = &f.blocks[b.index()];
        let ps: Vec<u32> = preds[b.index()].iter().map(|p| p.0).collect();
        let cold = if blk.is_cold { " cold" } else { "" };
        let _ = writeln!(o, "bb{}: preds {ps:?} depth {}{cold}", b.0, blk.loop_depth);
        for p in &blk.phis {
            let _ = write!(o, "  v{} = phi {:?}", p.dst.0, p.ty);
            for (b, v) in &p.args {
                let _ = write!(o, " [bb{}: v{}]", b.0, v.0);
            }
            o.push('\n');
        }
        for i in &blk.insts {
            let _ = writeln!(o, "  {}", inst(i));
        }
        let _ = writeln!(o, "  {}", term(&blk.term));
    }
    o
}

fn inst(i: &Inst) -> String {
    match i {
        Inst::Const { dst, ty, val } => format!("v{} = {ty:?} {val:#x}", dst.0),
        Inst::Call(ci) => {
            let args: Vec<u32> = ci.args.iter().map(|a| a.2.0).collect();
            let rets: Vec<u32> = ci.rets.iter().map(|a| a.2.0).collect();
            let pad = ci.lpad.map_or(String::new(), |b| format!(" lpad bb{}", b.0));
            format!("v{rets:?} = call {} v{args:?}{pad}", target(&ci.target))
        }
        other => clean(&format!("{other:?}")),
    }
}

fn term(t: &Terminator) -> String {
    match t {
        Terminator::Ret(vs) => format!("ret v{:?}", vs.iter().map(|v| v.2.0).collect::<Vec<_>>()),
        Terminator::TailCall { target: t, args } => {
            format!("tailcall {} v{:?}", target(t), args.iter().map(|v| v.2.0).collect::<Vec<_>>())
        }
        other => clean(&format!("{other:?}")),
    }
}

fn target(t: &CallTarget) -> String {
    match t {
        CallTarget::Direct(d) => format!("fn{d}"),
        CallTarget::Ext(e) => format!("ext{e}"),
        CallTarget::Indirect(v) => format!("*v{}", v.0),
    }
}

/// `Val(3)` -> `v3`, `BlockId(3)` -> `bb3`, `SlotId(3)` -> `s3` in a derived `Debug` text.
fn clean(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut rest = s;
    'outer: while !rest.is_empty() {
        for (pat, short) in [("Val(", "v"), ("BlockId(", "bb"), ("SlotId(", "s")] {
            if let Some(r) = rest.strip_prefix(pat)
                && let Some(end) = r.find(')')
            {
                o.push_str(short);
                o.push_str(&r[..end]);
                rest = &r[end + 1..];
                continue 'outer;
            }
        }
        let c = rest.chars().next().unwrap();
        o.push(c);
        rest = &rest[c.len_utf8()..];
    }
    o
}
