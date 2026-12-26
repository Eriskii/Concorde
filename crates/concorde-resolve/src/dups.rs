//! Duplicate definition detection (rustc E0428) over the GPU-sorted name table.
//!
//! `res_ent_post` already sorts `ekey` by `(container, ns, name)` and counts adjacent equal keys in
//! `status[st::DUPLICATES]`. When that counter is zero this check is O(1); otherwise it walks only
//! containers with `crate >= first_crate`, skipping non-definition entries (`use` imports, synthetic
//! `extern crate` entries), textual `macro_rules!`, and hygienically distinct opaque `macro` 2.0 items.

use crate::consts::{NONE, dk, res, slot, st};
use crate::input::{ArenaView, Hygiene};
use crate::tables::Resolved;
use concorde_cpu::FxSet;
use concorde_syntax::ast as k;

/// A duplicate item definition in the same container and namespace (rustc E0428).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateDef {
    /// Container index (`cinfo` index: module, enum, or trait).
    pub container: u32,
    /// Namespace (`NS_TYPE`, `NS_VALUE`, or `NS_MACRO`).
    pub ns: u32,
    /// Symbol id of the duplicated name.
    pub name: u32,
    /// DefId of the first definition (in arena order).
    pub first_def: u32,
    /// Arena node of the first definition.
    pub first_node: u32,
    /// Representative token of the first definition (its identifier token when `tok_aux` is given).
    pub first_tok: u32,
    /// DefId of the duplicate definition.
    pub dup_def: u32,
    /// Arena node of the duplicate definition.
    pub dup_node: u32,
    /// Representative token of the duplicate definition (its identifier token when `tok_aux` is given).
    pub dup_tok: u32,
    /// Crate index owning `container`.
    pub krate: u32,
}

/// Finds the identifier token of item `node` (skipping leading `ATTR` / `VIS_PATH` children), falling back to the first
/// non-attribute token of `node` when `tok_aux` is absent or does not match `name`.
pub(crate) fn item_name_tok(
    head: &[u32],
    size: &[u32],
    tok_lo: &[u32],
    tok_hi: &[u32],
    tok_aux: Option<&[u32]>,
    node: u32,
    name: u32,
) -> u32 {
    let n = node as usize;
    let t_lo = tok_lo.get(n).copied().unwrap_or(0);
    let t_hi = tok_hi.get(n).copied().unwrap_or(t_lo);
    let end = (node + size.get(n).copied().unwrap_or(1)).min(head.len() as u32);
    let mut c = node + 1;
    let mut after_attrs = t_lo;
    let mut header_end = t_hi;
    while c < end {
        let ck = head[c as usize] & 0xFFFF;
        if ck == k::ATTR as u32 || ck == k::VIS_PATH as u32 {
            after_attrs = after_attrs.max(tok_hi[c as usize]);
            c = c.saturating_add(size[c as usize].max(1));
        } else {
            header_end = tok_lo[c as usize].min(t_hi);
            break;
        }
    }
    if let Some(aux) = tok_aux {
        let lo = after_attrs as usize;
        let hi = (header_end as usize).min(aux.len()).min(lo + 32);
        // Scan backwards so raw identifiers (e.g. `pub fn r#pub()`) match the name token rather than a preceding keyword.
        for t in (lo..hi).rev() {
            if aux[t] == name {
                return t as u32;
            }
        }
    }
    if after_attrs < t_hi { after_attrs } else { t_lo }
}

/// Returns whether syntax contexts of two item-name tokens collide.
///
/// Semi-transparent (`macro_rules!`) items follow call-site hygiene in Rust and collide even across different
/// expansions; opaque (`macro` 2.0) items are distinct whenever their syntax contexts differ.
fn same_item_hygiene(tok_ctx: &[u32], opaque_def: &[u32], t1: u32, t2: u32) -> bool {
    if tok_ctx.is_empty() || opaque_def.is_empty() {
        return true;
    }
    let c1 = tok_ctx.get(t1 as usize).copied().unwrap_or(0);
    let c2 = tok_ctx.get(t2 as usize).copied().unwrap_or(0);
    if c1 == c2 {
        return true;
    }
    let op1 = opaque_def.get(c1 as usize).copied().unwrap_or(NONE) != NONE;
    let op2 = opaque_def.get(c2 as usize).copied().unwrap_or(NONE) != NONE;
    !(op1 || op2)
}

impl Resolved {
    /// Finds duplicate item definitions (rustc E0428) in containers belonging to crates `>= first_crate`.
    ///
    /// - Checks `NS_TYPE`, `NS_VALUE` (including unit/tuple struct & enum variant constructors), and `NS_MACRO`
    ///   (`macro` 2.0 only; textual `macro_rules!` is excluded).
    /// - Ignores `use` imports (`pre_val` is `0`/`ABSENT`, not `res::DEF`) and crate-root/synthetic `extern crate`
    ///   bindings (`parent == NONE`).
    /// - Respects opaque `macro` 2.0 hygiene via `hyg` and `tok_aux` (if provided).
    /// - Deduplicates reports per `(first_def, dup_def)` so a duplicate unit/tuple struct or variant is reported once.
    pub fn duplicate_defs(
        &self,
        arena: &ArenaView<'_>,
        hyg: Option<Hygiene<'_>>,
        tok_aux: Option<&[u32]>,
        first_crate: u32,
    ) -> Vec<DuplicateDef> {
        if first_crate as usize >= self.n_crates || self.status.as_slice()[st::DUPLICATES] == 0 {
            return Vec::new();
        }
        let n_conts = self.n(slot::CONTS);
        let n_entries = self.n(slot::ENTRIES);
        if n_conts == 0 || n_entries < 2 {
            return Vec::new();
        }

        let cinfo = self.cinfo.as_slice();
        let seg = self.seg.as_slice();
        let ekey = self.ekey.as_slice();
        let eperm = self.eperm.as_slice();
        let pre_val = self.pre_val.as_slice();
        let d0 = self.d0.as_slice();
        let d1 = self.d1.as_slice();
        let head = arena.head.as_slice();
        let size = arena.size.as_slice();
        let tok_lo = arena.tok_lo.as_slice();
        let tok_hi = arena.tok_hi.as_slice();

        let (tok_ctx, opaque_def): (&[u32], &[u32]) = match hyg {
            Some(h) if h.n_ctx > 0 => {
                let n = h.n_ctx as usize;
                let cc = h.ctx_crate.as_slice();
                if cc.len() >= 2 * n { (h.tok_ctx.as_slice(), &cc[n..2 * n]) } else { (&[], &[]) }
            }
            _ => (&[], &[]),
        };

        let sb = self.params.sym_bits;
        let sym_mask = (1u64 << sb) - 1;

        let mut out: Vec<DuplicateDef> = Vec::new();
        // Lazily initialized only on the first actual E0428 collision (0 heap allocs on valid crates).
        let mut reported: Option<FxSet<(u32, u32)>> = None;
        let mut run_defs: Vec<(u32, u32, u32)> = Vec::new(); // (def, node, name_tok)

        for c in 0..n_conts {
            let krate = cinfo[c][3];
            if krate < first_crate {
                continue;
            }
            let [lo_u32, hi_u32] = seg[c];
            let hi = (hi_u32 as usize).min(n_entries);
            let lo = (lo_u32 as usize).min(hi);
            if hi <= lo + 1 {
                continue;
            }
            let mut i = lo;
            while i + 1 < hi {
                let key = ekey[i];
                if ekey[i + 1] != key {
                    i += 1;
                    continue;
                }
                let mut j = i + 2;
                while j < hi && ekey[j] == key {
                    j += 1;
                }

                let ns = ((key >> sb) & 3) as u32;
                let name = (key & sym_mask) as u32;
                run_defs.clear();

                for &orig in &eperm[i..j] {
                    let pv = pre_val[orig as usize];
                    if res::class(pv) != res::DEF {
                        // Single `use` import (0 / ABSENT) or unresolved `extern crate` — not an item definition.
                        continue;
                    }
                    let d = res::payload(pv);
                    let info = d0[d as usize];
                    let node = info[0];
                    let par = info[3];
                    if par == NONE {
                        // Crate root def from `extern crate` or synthetic `extern crate core/std`.
                        continue;
                    }
                    // `macro_rules!` is textually scoped and may be redefined in the same module.
                    if (head[node as usize] & 0xFFFF) == k::MACRO_RULES as u32 {
                        continue;
                    }
                    // Verify `d` is owned by this container (unwrapping `extern { ... }` foreign blocks).
                    let mut owner = par;
                    if (d0[owner as usize][1] & 0xFF) == dk::FOREIGN_MOD {
                        owner = d0[owner as usize][3];
                    }
                    if owner == NONE || d1[owner as usize][1] != c as u32 {
                        continue;
                    }
                    if run_defs.iter().any(|&(prev_d, _, _)| prev_d == d) {
                        continue;
                    }
                    let ntok = item_name_tok(head, size, tok_lo, tok_hi, tok_aux, node, name);
                    run_defs.push((d, node, ntok));
                }

                if run_defs.len() >= 2 {
                    // Preserve arena/source order (`DefId` order) so the earliest definition is always `first`.
                    run_defs.sort_unstable_by_key(|&(d, _, _)| d);
                    for idx in 1..run_defs.len() {
                        let (dup_def, dup_node, dup_tok) = run_defs[idx];
                        if let Some(&(first_def, first_node, first_tok)) = run_defs[..idx]
                            .iter()
                            .find(|&&(_, _, t1)| same_item_hygiene(tok_ctx, opaque_def, t1, dup_tok))
                            && reported.get_or_insert_with(FxSet::default).insert((first_def, dup_def))
                        {
                            out.push(DuplicateDef {
                                container: c as u32,
                                ns,
                                name,
                                first_def,
                                first_node,
                                first_tok,
                                dup_def,
                                dup_node,
                                dup_tok,
                                krate,
                            });
                        }
                    }
                }

                i = j;
            }
        }

        out
    }
}
