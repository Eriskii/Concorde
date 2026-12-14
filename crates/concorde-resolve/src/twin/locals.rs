//! Twin of the locals of `res_body_paths` (`shaders/bodies.metal`): the slice of locals in scope (`add_local`), the
//! hygiene of locals (`same_local_ctx`) and where a binding is visible (`binding_scope`).

use super::bodies::{Arena, kk};
use super::{Meter, class};
use crate::consts::{NONE, bst, fuel, ovf};
use concorde_syntax::ast as k;

/// The locals in scope of one body thread: `(name, binding node, visible from node, scope end node)`.
pub(super) struct Locals<'a> {
    pub l: &'a mut [[u32; 4]],
    pub nl: usize,
}

impl Locals<'_> {
    /// `add_local`: compacts expired locals first when the slice is full; false on overflow, or when the compaction
    /// runs out of fuel (`fuel::LOCALS` steps, `ovf::FUEL`).
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        name: u32,
        node: u32,
        vis_from: u32,
        scope_end: u32,
        now: u32,
        o: &mut u32,
        m: &mut Meter,
    ) -> bool {
        let cap = self.l.len();
        if self.nl >= cap {
            let mut w = 0;
            for r in 0..self.nl {
                if r as u32 >= fuel::LOCALS {
                    *o |= ovf::FUEL;
                    m.note(class::LOCALS, r as u32);
                    return false;
                }
                let x = self.l[r];
                if x[3] > now {
                    self.l[w] = x;
                    w += 1;
                }
            }
            m.note(class::LOCALS, self.nl as u32);
            self.nl = w;
            if self.nl >= cap {
                return false;
            }
        }
        self.l[self.nl] = [name, node, vis_from, scope_end];
        self.nl += 1;
        true
    }
}

/// Marks of body-local `macro_rules!` a use's context may lose to see a local (`same_local_ctx`).
pub const LOCAL_MARKS: usize = 8;

/// `same_local_ctx`: hygiene of locals. A use (record node `u`) sees the binding at node `bind` (visible from node
/// `vis`) only if their names carry the same syntax context: a local a `macro_rules!` body introduces (`let mut b` in a
/// macro) is invisible to the call site's `b`, and the other way round (rustc compares local names with their
/// contexts). The mark of a `macro_rules!` declared inside a body comes off the use's context (`Arena::ctx_strip`, at
/// most `LOCAL_MARKS`) for a binding visible where that macro is declared (`Arena::ctx_def`): its body sees the locals
/// around its declaration, not the ones declared after it (rustc's `MacroDefinition` rib). The binding's name token
/// follows `ref` and `mut`. Without hygiene every token is in the root context.
pub(super) fn same_local_ctx(a: &Arena<'_>, bind: u32, vis: u32, u: u32) -> bool {
    if a.tok_ctx.is_empty() {
        return true;
    }
    let b = name_ctx(a, bind);
    let mut c = a.tok_ctx[a.tok_lo[u as usize] as usize];
    for _ in 0..LOCAL_MARKS {
        if c == b {
            return true;
        }
        let p = a.ctx_strip.get(c as usize).copied().unwrap_or(NONE);
        if p == NONE {
            return false;
        }
        let def = a.ctx_def.get(c as usize).copied().unwrap_or(NONE);
        if def != NONE && vis > def {
            return false;
        }
        c = p;
    }
    c == b
}

/// The syntax context of binding `bind`'s name (its token follows `ref` and `mut`); 0 without hygiene.
pub(super) fn name_ctx(a: &Arena<'_>, bind: u32) -> u32 {
    if a.tok_ctx.is_empty() {
        return 0;
    }
    let fl = a.flags(bind);
    let name_tok = a.tok_lo[bind as usize] + (fl & k::F_PAT_REF != 0) as u32 + (fl & k::F_PAT_MUT != 0) as u32;
    a.tok_ctx[name_tok as usize]
}

pub(super) fn status_of(o: u32) -> u32 {
    (if o & ovf::DEPTH != 0 { bst::DEPTH } else { 0 }) | (if o & ovf::FUEL != 0 { bst::FUEL } else { 0 })
}

/// Where binding node `i` (inside body `b`, which ends at `end`) becomes visible and where its scope ends: a `let`
/// binds after the statement until the end of its block, a match arm from its pattern on, closure parameters in the
/// closure, a `for` pattern in the loop body, `if let` / `while let` bindings after the `let` until the end of the then
/// block (the loop block), or until the end of the arm for an `if let` guard.
pub(super) fn binding_scope(a: &Arena<'_>, b: u32, i: u32, end: u32, o: &mut u32, m: &mut Meter) -> (u32, u32) {
    let mut owner = a.parent[i as usize];
    let mut f = 0;
    while owner != NONE && owner > b {
        f += 1;
        if f > fuel::UP {
            *o |= ovf::FUEL;
            owner = NONE;
            break;
        }
        let ok = a.kind(owner);
        if ok == kk(k::STMT_LET)
            || ok == kk(k::ARM)
            || ok == kk(k::E_CLOSURE)
            || ok == kk(k::E_FOR)
            || ok == kk(k::E_LET)
        {
            break;
        }
        owner = a.parent[owner as usize];
    }
    m.note(class::UP, f);
    let (mut vf, mut se) = (i + 1, end);
    let ok = if owner != NONE && owner > b { a.kind(owner) } else { 0 };
    let oend = if owner != NONE { owner.wrapping_add(a.size(owner)) } else { 0 };
    if ok == kk(k::STMT_LET) {
        vf = oend;
        let blk = a.parent[owner as usize];
        se = blk.wrapping_add(a.size(blk));
    } else if ok == kk(k::ARM) || ok == kk(k::E_CLOSURE) {
        // From the pattern on: the same start for every alternative of an or-pattern, so they bind the name once.
        vf = owner + 1;
        se = oend;
    } else if ok == kk(k::E_FOR) {
        let (mut last, mut c) = (owner + 1, owner + 1);
        let mut f = 0;
        while c < oend {
            f += 1;
            if f > fuel::KIDS {
                *o |= ovf::FUEL;
                break;
            }
            last = c;
            c = c.wrapping_add(a.size(c));
        }
        m.note(class::KIDS, f);
        vf = last;
        se = oend;
    } else if ok == kk(k::E_LET) {
        // After the `let` expression, until the end of the then block (while: the loop block).
        vf = oend;
        let mut q = a.parent[owner as usize];
        let mut f = 0;
        while q != NONE && q > b && a.kind(q) != kk(k::E_IF) && a.kind(q) != kk(k::E_WHILE) && a.kind(q) != kk(k::ARM) {
            f += 1;
            if f > fuel::UP {
                *o |= ovf::FUEL;
                q = NONE;
                break;
            }
            q = a.parent[q as usize];
        }
        m.note(class::UP, f);
        se = vf;
        if q != NONE && q > b {
            let qend = q.wrapping_add(a.size(q));
            let mut c = q + 1;
            let mut f = 0;
            if a.kind(q) == kk(k::ARM) {
                // An `if let` guard: its bindings are visible in the arm's body.
                se = qend;
            } else if a.kind(q) == kk(k::E_WHILE) {
                let mut lc = q + 1;
                while c < qend {
                    f += 1;
                    if f > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    lc = c;
                    c = c.wrapping_add(a.size(c));
                }
                se = lc.wrapping_add(a.size(lc));
            } else {
                se = qend;
                let mut in_cond = false;
                while c < qend {
                    f += 1;
                    if f > fuel::KIDS {
                        *o |= ovf::FUEL;
                        break;
                    }
                    let cur = c;
                    c = c.wrapping_add(a.size(cur));
                    if cur <= owner && owner < cur.wrapping_add(a.size(cur)) {
                        in_cond = true;
                        continue;
                    }
                    if in_cond && a.kind(cur) == kk(k::E_BLOCK) {
                        se = cur.wrapping_add(a.size(cur));
                        break;
                    }
                }
            }
            m.note(class::KIDS, f);
        }
    }
    (vf, se)
}
