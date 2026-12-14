//! `CONCORDE_BORROWCK_SHOW=<def path part>`: the matching typed bodies node by node with what the borrow checker
//! reads (types' kinds, adjustments, callees, binding modes, resolutions, closures), then their points.

use crate::Cx;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::res;
use concorde_ty::consts::tk;

pub fn body(cx: &Cx<'_>, tb: &TypedBody) -> String {
    let b = &tb.body;
    let mut s = String::new();
    let path = cx.f.paths.get(tb.def as usize).map_or("?", |p| p.as_str());
    s.push_str(&format!("== {path} (def {})\n", tb.def));
    for n in 0..b.len() {
        let mut depth = 0;
        let mut p = b.parent[n];
        while p != concorde_check::ast::NONE && depth < 64 {
            depth += 1;
            p = b.parent[p as usize];
        }
        let t = tb.ty[n];
        let tk_name = tk::NAMES.get(cx.tys.kind(t) as usize).copied().unwrap_or("?");
        s.push_str(&format!("{n:5} {}{} : {tk_name}#{t}", "  ".repeat(depth), k::kind_name(b.kind[n])));
        s.push_str(&format!(" fl={:#x}", b.flags[n]));
        let r = b.res[n];
        if r != 0 {
            s.push_str(&format!(" res={}:{}", res::class(r), res::payload(r)));
        }
        if let Some(a) = tb.adj.get(&(n as u32)) {
            s.push_str(&format!(" adj={a:?}"));
        }
        if let Some((d, _)) = tb.callee.get(&(n as u32)) {
            let dp = cx.f.paths.get(*d as usize).map_or("?", |p| p.as_str());
            s.push_str(&format!(" callee={dp}#{d}"));
        }
        if tb.bm[n] != 255 {
            s.push_str(&format!(
                " bm={} pexp={}",
                tb.bm[n],
                tk::NAMES.get(cx.tys.kind(tb.pexp[n]) as usize).unwrap_or(&"?")
            ));
        }
        if let Some(c) = tb.padj.get(&(n as u32)) {
            s.push_str(&format!(" padj={c}"));
        }
        if b.alias[n] != concorde_check::ast::NONE {
            s.push_str(&format!(" alias={}", b.alias[n]));
        }
        s.push('\n');
    }
    for c in &tb.closures {
        s.push_str(&format!("closure node {} kind {} caps", c.node, c.kind));
        for cap in &c.caps {
            s.push_str(&format!(" [var {} {:?} kind {}]", cap.var, cap.projs, cap.kind));
        }
        s.push('\n');
    }
    s
}

/// The points of a built body, block by block, with the loans and the flow edges.
pub fn ir(ir: &crate::ir::Ir) -> String {
    use crate::ir::op;
    let mut s = String::new();
    for (i, l) in ir.locals.iter().enumerate() {
        s.push_str(&format!(
            "local {i}: node {} mut {} val {} path {} param {}\n",
            l.node as i64, l.mutable, l.val as i64, l.path, l.param
        ));
    }
    for (i, l) in ir.loans.iter().enumerate() {
        s.push_str(&format!(
            "loan {i}: place {:?} mut {} 2ph {} node {} slot {}\n",
            ir.places[l.place as usize], l.mutable, l.two_phase, l.node, l.slot
        ));
    }
    s.push_str(&format!("edges {:?}\nret {} params {:?}\n", ir.edges, ir.ret_val as i64, ir.param_vals));
    for (b, pts) in ir.blocks.iter().enumerate() {
        s.push_str(&format!("bb{b} -> {:?}\n", ir.succ[b]));
        for p in pts {
            let name = match p.op {
                op::ACCESS => "ACCESS",
                op::LOAN => "LOAN",
                op::ACTIVATE => "ACTIVATE",
                op::MOVE => "MOVE",
                op::INIT => "INIT",
                op::USE => "USE",
                op::DEF => "DEF",
                op::DEAD => "DEAD",
                op::ASSIGN => "ASSIGN",
                op::DECL => "DECL",
                _ => "?",
            };
            let extra = if p.op == op::ACCESS { format!(" {:?}", ir.places[p.a as usize]) } else { String::new() };
            s.push_str(&format!("    {name} {} {}{extra} @{}\n", p.a as i64, p.b, p.node));
        }
    }
    s
}
