//! Pieces of the tables' serial tail (`tables` in `mod.rs`): the constructors' signatures, and the scans of the arena
//! that the tail's passes take from threads beside the solver world's build (so the tail only applies them).

use super::Facts;
use crate::ast::NONE;
use concorde_resolve::consts::dk;
use concorde_syntax::ast as k;
use concorde_ty::dump::Dump;
use concorde_ty::solve_cpu::{Tcx, World as SWorld};

/// Tuple-struct and tuple-variant constructors are functions: give their defs a fn-pointer type (the solver's
/// `Fn*` builtins and `inst_sig` read `ty_of`), over the ADT's identity arguments.
pub(super) fn ctor_sigs(f: &Facts, w: &mut SWorld, tcx: &mut Tcx, tuple_ctors: &[u32]) {
    use concorde_ty::consts::tk;
    let mut l = Vec::with_capacity(8);
    let mut ident = Vec::with_capacity(8);
    for &d in tuple_ctors {
        if (d as usize) >= w.defs.len() || f.ctor[d as usize] != 1 || !matches!(w.kind(d), dk::STRUCT | dk::VARIANT) {
            continue;
        }
        let adt = if w.kind(d) == dk::VARIANT { w.parent(d) } else { d };
        let Some(params) = f.param_defs.get(&adt) else {
            if w.gen_total[adt as usize] != 0 {
                continue;
            }
            let fields = f.fields.get(&d).map(|v| v.as_slice()).unwrap_or(&[]);
            l.clear();
            l.push(0u32);
            l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
            l.push(tcx.adt(adt, &[]));
            let lid = tcx.intern_list(&l);
            w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
            continue;
        };
        if f.const_params.contains_key(&adt) || params.len() != w.gen_total[adt as usize] as usize {
            continue;
        }
        ident.clear();
        for &p in params {
            ident.push(tcx.mk(tk::PARAM, f.param_index[&p], w.defs[p as usize].name));
        }
        let fields = f.fields.get(&d).map(|v| v.as_slice()).unwrap_or(&[]);
        l.clear();
        l.push(0u32);
        l.extend(fields.iter().map(|&x| w.ty_of[x as usize]));
        l.push(tcx.adt(adt, &ident));
        let lid = tcx.intern_list(&l);
        w.ty_of[d as usize] = tcx.mk(tk::FN_PTR, lid, 0);
    }
}

#[derive(Default)]
pub(super) struct Discriminants {
    pub sites: Vec<(u32, u32)>,
    pub values: concorde_ty::solve_cpu::tcx::FxMap<u32, Option<i128>>,
}

/// Result of the fused single-pass def scan (`collect_def_sites`): `impl Trait` sites, `async`/`gen` fns, TAIT/ATPIT
/// sites, delegated fn sites, and explicit enum discriminant values / non-literal sites.
pub(super) type DefSites = (
    Vec<super::synth::Site>,
    Vec<u32>,
    super::tait::Sites,
    Vec<super::deleg::DelegSite>,
    Discriminants,
);

/// Fused single-pass scan over `dump.defs` collecting `impl_trait_sites`, `async_sites`, `tait_sites` raw aliases,
/// `deleg::find_sites`, and `anon::discriminant_sites` in one cache-friendly pass instead of 5 separate sweeps.
/// Splits across up to `pieces` scoped threads for large worlds (`>= 16k` defs), preserving exact ascending def order.
pub(super) fn collect_def_sites(
    dump: &Dump<'_>,
    ex: &concorde_expand::driver::Expander,
    merged_old: &[u32],
    pieces: usize,
) -> DefSites {
    struct ReadOnlyRef<T>(*const T);
    // SAFETY: `collect_def_sites` only reads immutable CPU slices (`ast`, `lex`, `src`, `defs`, `ex`) from
    // `Dump` and `Expander`, never touches `Dump`'s `GpuBuffer` handles, and joins all scoped workers before
    // returning.
    unsafe impl<T> Send for ReadOnlyRef<T> {}
    unsafe impl<T> Sync for ReadOnlyRef<T> {}
    impl<T> Clone for ReadOnlyRef<T> {
        fn clone(&self) -> Self {
            *self
        }
    }
    impl<T> Copy for ReadOnlyRef<T> {}
    impl<T> ReadOnlyRef<T> {
        // SAFETY: caller guarantees the referent outlives the call and is accessed read-only.
        unsafe fn as_ref<'a>(self) -> &'a T {
            unsafe { &*self.0 }
        }
    }

    let dump_ref = ReadOnlyRef(dump as *const Dump<'_>);
    let ex_ref = ReadOnlyRef(ex as *const concorde_expand::driver::Expander);
    let scan_slice = move |lo: usize, hi: usize| {
        // SAFETY: `dump` and `ex` outlive the scoped worker threads and are only accessed read-only.
        let dump = unsafe { dump_ref.as_ref() };
        let ex = unsafe { ex_ref.as_ref() };
        let p = &dump.c.parsed;
        let ast = &p.ast;
        let (head, parent, size, tok_lo, tok_hi) = (
            ast.head.as_slice(),
            ast.parent.as_slice(),
            ast.size.as_slice(),
            ast.tok_lo.as_slice(),
            ast.tok_hi.as_slice(),
        );
        let (lex_lo, lex_hi, src) = (p.lex.lo.as_slice(), p.lex.hi.as_slice(), p.src());
        let mut impl_s = Vec::new();
        let mut async_s = Vec::new();
        let mut tait_raw: Vec<super::tait::RawTait> = Vec::new();
        let mut deleg_s = Vec::new();
        let mut discr_s = Discriminants::default();
        let (mut impls, mut ret_impls) = (Vec::new(), Vec::new());
        let mut tait_leaves = Vec::new();
        let mut discr_toks = Vec::new();
        for (off, def) in dump.defs[lo..hi].iter().enumerate() {
            let i = lo + off;
            let n = def.node;
            if n == NONE {
                continue;
            }
            match def.kind {
                dk::FN | dk::ASSOC_FN => {
                    let h = head[n as usize];
                    if k::flags_of(h) & (k::F_ASYNC | k::F_GEN) != 0 {
                        async_s.push(i as u32);
                    }
                    super::deleg::check_fn_site(dump, ex, merged_old, parent, def.id, n, &mut deleg_s);
                    super::synth::check_impl_trait_fn(
                        dump,
                        head,
                        size,
                        def.id,
                        n,
                        h,
                        &mut impls,
                        &mut ret_impls,
                        &mut impl_s,
                    );
                }
                dk::TY_ALIAS => {
                    tait_leaves.clear();
                    super::synth::impl_nodes(dump, n, &mut tait_leaves);
                    if !tait_leaves.is_empty() {
                        tait_raw.push((def.id, def.parent, def.name, std::mem::take(&mut tait_leaves), false));
                    }
                }
                dk::ASSOC_TY if def.parent != NONE && dump.defs[def.parent as usize].kind == dk::IMPL => {
                    tait_leaves.clear();
                    super::synth::impl_nodes(dump, n, &mut tait_leaves);
                    if !tait_leaves.is_empty() {
                        tait_raw.push((def.id, def.parent, def.name, std::mem::take(&mut tait_leaves), true));
                    }
                }
                dk::VARIANT => {
                    super::anon::check_variant_discriminants(
                        dump,
                        head,
                        size,
                        tok_lo,
                        tok_hi,
                        lex_lo,
                        lex_hi,
                        src,
                        def.id,
                        n as usize,
                        &mut discr_toks,
                        &mut discr_s,
                    );
                }
                _ => {}
            }
        }
        (impl_s, async_s, tait_raw, deleg_s, discr_s)
    };
    let n_defs = dump.defs.len();
    let workers = pieces.clamp(1, 4);
    let (impl_s, async_s, tait_raw, deleg_s, discr_s) = if workers == 1 || n_defs < 16_384 {
        scan_slice(0, n_defs)
    } else {
        let per = n_defs.div_ceil(workers);
        let parts: Vec<_> = std::thread::scope(|sc| {
            let hs: Vec<_> = (1..workers)
                .map(|w| {
                    let lo = (w * per).min(n_defs);
                    let hi = ((w + 1) * per).min(n_defs);
                    sc.spawn(move || scan_slice(lo, hi))
                })
                .collect();
            let mut out = Vec::with_capacity(workers);
            out.push(scan_slice(0, per.min(n_defs)));
            out.extend(hs.into_iter().map(|h| h.join().expect("collect_def_sites worker")));
            out
        });
        let mut it = parts.into_iter();
        let (mut impl_s, mut async_s, mut tait_raw, mut deleg_s, mut discr_s) = it.next().unwrap();
        for (im, asy, tr, dl, ds) in it {
            impl_s.extend(im);
            async_s.extend(asy);
            tait_raw.extend(tr);
            deleg_s.extend(dl);
            discr_s.sites.extend(ds.sites);
            discr_s.values.extend(ds.values);
        }
        (impl_s, async_s, tait_raw, deleg_s, discr_s)
    };
    let tait_s = super::tait::finish_tait_sites(dump, tait_raw);
    (impl_s, async_s, tait_s, deleg_s, discr_s)
}

/// Attributes matching `want_sym` on fn inputs in `crates` (`#[rustc_splat]`), in def order: `(index into
/// `dump.defs`, input index, attribute symbol)`. Only called when at least one crate enables `#![feature(splat)]`,
/// avoiding an unconditional 500k-def / 300k-param AST walk on normal builds.
pub fn input_attr_sites_for_crates(dump: &Dump<'_>, crates: &[u32], want_sym: u32) -> Vec<(u32, u32, u32)> {
    let ast = &dump.c.parsed.ast;
    let (head, size, payload) = (ast.head.as_slice(), ast.size.as_slice(), ast.payload.as_slice());
    let kind = |n: usize| k::kind_of(head[n]);
    // The children of `n`, in order (`Parsed::children` without the vector).
    let kids = |n: usize| {
        let end = n + size[n] as usize;
        let mut c = n + 1;
        std::iter::from_fn(move || {
            (c < end).then(|| {
                let at = c;
                c = c.saturating_add((size[c] as usize).max(1));
                at
            })
        })
    };
    let mut out = vec![];
    for (i, def) in dump.defs.iter().enumerate() {
        if !matches!(def.kind, dk::FN | dk::ASSOC_FN) || def.node == NONE || !crates.contains(&def.krate) {
            continue;
        }
        let Some(params) = kids(def.node as usize).find(|&c| kind(c) == k::PARAMS) else { continue };
        for (j, p) in kids(params).filter(|&c| matches!(kind(c), k::PARAM | k::SELF_PARAM)).enumerate() {
            for a in kids(p).filter(|&a| kind(a) == k::ATTR && payload[a] == want_sym) {
                out.push((i as u32, j as u32, payload[a]));
            }
        }
    }
    out
}
