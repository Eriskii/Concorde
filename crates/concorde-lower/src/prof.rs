//! Development aid (`CONCORDE_LOWER_PROF=1`): exclusive and inclusive time per kind of lowering work, summed over the
//! shards, printed after the merge. Built on the solver's span stack (`concorde_ty::solve_cpu::span`), so the solver's
//! own spans (root cache, drive) appear in the same table; this module's kinds are at `span::TY + kind`. A span costs
//! about 40 ns when on (the small kinds are rough), one relaxed load when off.

use concorde_ty::solve_cpu::span::{self as tspan, Totals};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};

/// Span kinds.
pub mod sp {
    pub const FN: usize = 0;
    pub const BODY_OF: usize = 1;
    pub const FX_NEW: usize = 2;
    pub const INCOMING: usize = 3;
    pub const FINISH: usize = 4;
    pub const STENCIL: usize = 5;
    pub const MONO: usize = 6;
    pub const TL: usize = 7;
    pub const FUNC_ID: usize = 8;
    pub const RESOLVE: usize = 9;
    pub const STMT: usize = 10;
    pub const BIND_PAT: usize = 11;
    pub const TEST_PAT: usize = 12;
    pub const DROP: usize = 13;
    pub const EMIT_CALL: usize = 14;
    pub const CANON: usize = 15;
    pub const ADJ: usize = 16;
    pub const CEVAL: usize = 17;
    pub const NEEDS_DROP: usize = 18;
    pub const DECANON: usize = 19;
    /// `EXPR + expr_slot(kind)`: one `expr_kind` call of that kind.
    pub const EXPR: usize = 20;
    pub const N_EXPR: usize = 22;
    pub const N: usize = EXPR + N_EXPR;
    pub const NAMES: [&str; EXPR] = [
        "per fn (other)",
        "body_of",
        "Fx::new",
        "incoming",
        "finish",
        "stencil check",
        "mono (uncached)",
        "layout (uncached)",
        "func_id",
        "resolve_instance",
        "stmt (own)",
        "bind_pat",
        "test_pat",
        "drops",
        "emit_call",
        "canonical key",
        "adjustments",
        "const eval",
        "needs_drop",
        "decanon",
    ];
    pub const EXPR_NAMES: [&str; N_EXPR] = [
        "lit",
        "path",
        "unary",
        "binary",
        "assign",
        "call",
        "cast",
        "ref",
        "block",
        "if",
        "match",
        "loop",
        "return",
        "break",
        "tuple",
        "array",
        "struct",
        "range",
        "closure",
        "try",
        "format_args",
        "other",
    ];
}

const _: () = assert!(tspan::TY + sp::N <= tspan::MAX);

/// 0 unknown, 1 off, 2 on.
static ON: AtomicU8 = AtomicU8::new(0);
static TOTAL: Mutex<Option<Totals>> = Mutex::new(None);

pub fn enabled() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let on = std::env::var_os("CONCORDE_LOWER_PROF").is_some_and(|v| !v.is_empty() && v != "0");
            ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            if on {
                tspan::set_level(1);
            }
            on
        }
        v => v == 2,
    }
}

/// A timed region of kind `kind` (`sp`).
#[inline]
pub fn span(kind: usize) -> tspan::Span {
    tspan::span(tspan::TY + kind)
}

/// The slot of an expression kind in `sp::EXPR_NAMES`.
pub fn expr_slot(kd: u16) -> usize {
    use concorde_check::ast::k;
    match kd {
        k::E_LIT => 0,
        k::E_PATH | k::E_FIELD_INIT => 1,
        k::E_UNARY => 2,
        k::E_BINARY => 3,
        k::E_ASSIGN | k::E_ASSIGN_OP => 4,
        k::E_CALL | k::E_METHOD => 5,
        k::E_CAST => 6,
        k::E_REF => 7,
        k::E_BLOCK => 8,
        k::E_IF => 9,
        k::E_MATCH => 10,
        k::E_LOOP | k::E_WHILE | k::E_FOR => 11,
        k::E_RETURN => 12,
        k::E_BREAK | k::E_CONTINUE => 13,
        k::E_TUPLE => 14,
        k::E_ARRAY | k::E_REPEAT => 15,
        k::E_STRUCT => 16,
        k::E_RANGE => 17,
        k::E_CLOSURE => 18,
        k::E_TRY => 19,
        k::E_FORMAT_ARGS => 20,
        _ => 21,
    }
}

/// Adds this thread's totals to the process's (each shard thread, when it is done).
pub fn flush() {
    if !enabled() {
        return;
    }
    let t = tspan::take_local();
    let mut g = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    g.get_or_insert_with(Totals::default).add(&t);
}

/// The table of what the shards flushed (exclusive time first), and resets it.
pub fn report() -> String {
    let Some(t) = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).take() else { return String::new() };
    let mut rows: Vec<(String, u64, u64, u64)> = vec![];
    for i in 0..tspan::MAX {
        if t.calls[i] == 0 {
            continue;
        }
        let name = if i < tspan::k::NAMES.len() {
            tspan::k::NAMES[i].to_string()
        } else if i >= tspan::TY && i - tspan::TY < sp::EXPR {
            sp::NAMES[i - tspan::TY].to_string()
        } else if (tspan::TY + sp::EXPR..tspan::TY + sp::N).contains(&i) {
            format!("expr {}", sp::EXPR_NAMES[i - tspan::TY - sp::EXPR])
        } else {
            format!("kind {i}")
        };
        rows.push((name, t.excl_ns[i], t.incl_ns[i], t.calls[i]));
    }
    rows.sort_by_key(|r| std::cmp::Reverse(r.1));
    let total: u64 = rows.iter().map(|r| r.1).sum();
    let mut out = format!(
        "[lower] profile: {:.1} ms instrumented (summed over shards); interning {} mk ({} new), {} lists ({} new)\n",
        total as f64 / 1e6,
        t.mk[0],
        t.mk[1],
        t.lists[0],
        t.lists[1]
    );
    out.push_str("  span                       excl ms      %   incl ms      calls  ns/call\n");
    for (name, ex, inc, calls) in rows {
        out.push_str(&format!(
            "  {name:24} {:9.2} {:5.1}% {:9.2} {calls:10} {:8}\n",
            ex as f64 / 1e6,
            100.0 * ex as f64 / total.max(1) as f64,
            inc as f64 / 1e6,
            ex / calls.max(1)
        ));
    }
    out
}
