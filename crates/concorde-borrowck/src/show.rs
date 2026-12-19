//! `CONCORDE_BORROWCK_SHOW=<def path part>`: the matching typed bodies node by node with what the borrow checker
//! reads (types' kinds, adjustments, callees, binding modes, resolutions, closures), then their points.

use crate::Cx;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::res;
use concorde_ty::consts::tk;
use std::fmt::Write as _;

pub fn body(cx: &Cx<'_>, tb: &TypedBody) -> String {
    let b = &tb.body;
    let mut s = String::new();
    let path = cx.f.paths.get(tb.def as usize).map_or("?", |p| p.as_str());
    let _ = writeln!(s, "== {path} (def {})", tb.def);
    for n in 0..b.len() {
        let mut depth = 0;
        let mut p = b.parent[n];
        while p != concorde_check::ast::NONE && depth < 64 {
            depth += 1;
            p = b.parent[p as usize];
        }
        let t = tb.ty[n];
        let tk_name = tk::NAMES.get(cx.tys.kind(t) as usize).copied().unwrap_or("?");
        let _ = write!(s, "{n:5} {:w$}{} : {tk_name}#{t} fl={:#x}", "", k::kind_name(b.kind[n]), b.flags[n], w = depth * 2);
        let r = b.res[n];
        if r != 0 {
            let _ = write!(s, " res={}:{}", res::class(r), res::payload(r));
        }
        if let Some(a) = tb.adj.get(&(n as u32)) {
            let _ = write!(s, " adj={a:?}");
        }
        if let Some((d, _)) = tb.callee.get(&(n as u32)) {
            let dp = cx.f.paths.get(*d as usize).map_or("?", |p| p.as_str());
            let _ = write!(s, " callee={dp}#{d}");
        }
        if tb.bm[n] != 255 {
            let _ = write!(s, " bm={} pexp={}", tb.bm[n], tk::NAMES.get(cx.tys.kind(tb.pexp[n]) as usize).unwrap_or(&"?"));
        }
        if let Some(c) = tb.padj.get(&(n as u32)) {
            let _ = write!(s, " padj={c}");
        }
        if b.alias[n] != concorde_check::ast::NONE {
            let _ = write!(s, " alias={}", b.alias[n]);
        }
        s.push('\n');
    }
    for c in &tb.closures {
        let _ = write!(s, "closure node {} kind {} caps", c.node, c.kind);
        for cap in &c.caps {
            let _ = write!(s, " [var {} {:?} kind {}]", cap.var, cap.projs, cap.kind);
        }
        s.push('\n');
    }
    s
}

/// The points of a built body, block by block, with the loans and the flow edges.
pub fn ir(ir: &crate::ir::Ir) -> String {
    const OP_NAMES: [&str; 10] = ["ACCESS", "LOAN", "ACTIVATE", "MOVE", "INIT", "USE", "DEF", "DEAD", "ASSIGN", "DECL"];
    let mut s = String::new();
    for (i, l) in ir.locals.iter().enumerate() {
        let _ = writeln!(s, "local {i}: node {} mut {} val {} path {} param {}", l.node as i64, l.mutable, l.val as i64, l.path, l.param);
    }
    for (i, l) in ir.loans.iter().enumerate() {
        let _ = writeln!(s, "loan {i}: place {:?} mut {} 2ph {} node {} slot {}", ir.places[l.place as usize], l.mutable, l.two_phase, l.node, l.slot);
    }
    let _ = writeln!(s, "edges {:?}\nret {} params {:?}", ir.edges, ir.ret_val as i64, ir.param_vals);
    for (b, pts) in ir.blocks.iter().enumerate() {
        let _ = writeln!(s, "bb{b} -> {:?}", ir.succ[b]);
        for p in pts {
            let name = OP_NAMES.get(p.op as usize).copied().unwrap_or("?");
            let _ = write!(s, "    {name} {} {}", p.a as i64, p.b);
            if p.op == crate::ir::op::ACCESS {
                let _ = write!(s, " {:?}", ir.places[p.a as usize]);
            }
            let _ = writeln!(s, " @{}", p.node);
        }
    }
    s
}
