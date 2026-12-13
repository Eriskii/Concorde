//! Coroutine layouts, ported from `rustc_abi::layout::coroutine` (rustc 1.99.1): the upvars, the tag and the saved
//! locals that are live across more than one suspension point (or conflict with a local of another one) form a
//! prefix; each suspension point's other locals overlap the other points' after it. No niche (#63818).
//!
//! The saved locals and their storage conflicts are what rustc's `StateTransform` computes from MIR; Concorde's
//! lowering computes them from the body it emits (`concorde-lower` `coro_live.rs`) and hands them over as a
//! `CoroShape`.

use crate::abi::*;
use crate::calc::{StructKind, univariant};
use crate::data::*;
use crate::repr::*;

/// A saved local of a coroutine: its size, alignment and largest niche (at its offset 0).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SavedLocal {
    pub size: u64,
    pub align: u64,
    pub niche: Option<Niche>,
}

/// What a coroutine's body saves while suspended.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct CoroShape {
    /// The saved locals, in their order (rustc's MIR local order).
    pub locals: Vec<SavedLocal>,
    /// Per suspension point (variant `3 + k`), the saved locals live there, ascending.
    pub variant_fields: Vec<Vec<u32>>,
    /// Storage conflicts between saved locals: bit `a * n + b`, symmetric (`compute_storage_conflicts`).
    pub conflicts: Vec<u64>,
}

impl CoroShape {
    pub fn conflict(&self, a: usize, b: usize) -> bool {
        let i = a * self.locals.len() + b;
        self.conflicts.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 != 0)
    }

    /// The tag: the smallest unsigned integer that holds the largest state (`3 + suspension points - 1`).
    pub fn tag_int(&self) -> Integer {
        Integer::fit_unsigned((3 + self.variant_fields.len() - 1) as u128)
    }
}

/// A coroutine's layout with where its saved locals and tag are.
#[derive(Clone, Debug)]
pub struct CoroLayout {
    pub layout: Layout,
    /// Offset of each saved local (in the prefix, or in its variant's region).
    pub local_offsets: Vec<u64>,
    pub tag_offset: u64,
    pub tag: Integer,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Elig {
    Unassigned,
    Assigned(usize),
    Ineligible,
}

fn saved_layout(l: &SavedLocal) -> L {
    let mut lay = Layout::unit(true);
    lay.size = l.size;
    lay.align = l.align.max(1);
    lay.unadjusted_abi_align = lay.align;
    lay.largest_niche = l.niche;
    std::sync::Arc::new(lay)
}

/// `coroutine_saved_local_eligibility`: which saved locals go to the prefix, and the variant of the others.
fn eligibility(sh: &CoroShape) -> (Vec<bool>, Vec<Elig>) {
    let n = sh.locals.len();
    let mut asg = vec![Elig::Unassigned; n];
    let mut inel = vec![false; n];
    for (vi, fields) in sh.variant_fields.iter().enumerate() {
        for &l in fields {
            let l = l as usize;
            match asg[l] {
                Elig::Unassigned => asg[l] = Elig::Assigned(3 + vi),
                Elig::Assigned(_) => {
                    inel[l] = true;
                    asg[l] = Elig::Ineligible;
                }
                Elig::Ineligible => {}
            }
        }
    }
    let count = |a: usize| (0..n).filter(|&b| sh.conflict(a, b)).count();
    for a in 0..n {
        let ca = count(a);
        if inel[a] {
            continue;
        }
        for b in 0..n {
            if !sh.conflict(a, b) || inel[b] || asg[a] == asg[b] {
                continue;
            }
            // The one with more conflicts goes to the prefix (`local_b` when equal).
            let remove = if ca > count(b) { a } else { b };
            inel[remove] = true;
            asg[remove] = Elig::Ineligible;
        }
    }
    // A single variant in use cannot overlap anything: everything goes to the prefix, packed with the tag.
    let mut used = vec![false; 3 + sh.variant_fields.len()];
    for x in &asg {
        if let Elig::Assigned(v) = *x {
            used[v] = true;
        }
    }
    if used.iter().filter(|&&u| u).count() < 2 {
        inel.iter_mut().for_each(|x| *x = true);
        asg.iter_mut().for_each(|x| *x = Elig::Ineligible);
    }
    (inel, asg)
}

/// The layout of a coroutine with these upvars and saved locals (`rustc_abi::layout::coroutine::layout`).
pub fn coroutine_layout(upvars: &[L], sh: &CoroShape) -> R<CoroLayout> {
    let n = sh.locals.len();
    let (inel, asg) = eligibility(sh);
    let locals: Vec<L> = sh.locals.iter().map(saved_layout).collect();
    let tag_index = upvars.len();
    let tag_int = sh.tag_int();
    let max_discr = (3 + sh.variant_fields.len() - 1) as u128;
    let tag = Scalar::Initialized {
        value: Primitive::Int(tag_int, false),
        valid_range: WrappingRange { start: 0, end: max_discr },
    };
    let promoted: Vec<usize> = (0..n).filter(|&l| inel[l]).collect();
    let mut prefix_fields: Vec<L> = upvars.to_vec();
    prefix_fields.push(std::sync::Arc::new(Layout::scalar(tag)));
    prefix_fields.extend(promoted.iter().map(|&l| locals[l].clone()));
    let prefix = univariant(&prefix_fields, &Repr::default(), StructKind::AlwaysSized)?;
    let FieldsShape::Arbitrary { offsets, in_memory_order } = &prefix.fields else { unreachable!() };
    let b_start = tag_index + 1;
    let outer_offsets = offsets[..b_start].to_vec();
    let outer_order: Vec<u32> = in_memory_order.iter().copied().filter(|&i| (i as usize) < b_start).collect();
    let mut local_offsets = vec![0u64; n];
    for (j, &l) in promoted.iter().enumerate() {
        local_offsets[l] = offsets[b_start + j];
    }
    let (mut size, mut align) = (prefix.size, prefix.align);
    for v in 0..3 + sh.variant_fields.len() {
        let only: Vec<usize> = (0..n).filter(|&l| asg[l] == Elig::Assigned(v)).collect();
        let fields: Vec<L> = only.iter().map(|&l| locals[l].clone()).collect();
        let var = univariant(&fields, &Repr::default(), StructKind::Prefixed(prefix.size, prefix.align))?;
        let FieldsShape::Arbitrary { offsets: vo, .. } = &var.fields else { unreachable!() };
        for (j, &l) in only.iter().enumerate() {
            local_offsets[l] = vo[j];
        }
        size = size.max(var.size);
        align = align.max(var.align);
    }
    let size = align_to(size, align);
    let layout = Layout {
        variants: Variants::Single { index: 0 },
        fields: FieldsShape::Arbitrary { offsets: outer_offsets.clone(), in_memory_order: outer_order },
        backend_repr: BackendRepr::Memory { sized: true },
        // Niches inside coroutines are suppressed (#63818).
        largest_niche: None,
        uninhabited: prefix.uninhabited,
        align,
        size,
        max_repr_align: None,
        unadjusted_abi_align: align,
    };
    Ok(CoroLayout { layout, local_offsets, tag_offset: outer_offsets[tag_index], tag: tag_int })
}
