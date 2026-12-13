//! Method probing as a join (docs/GPU-FIRST.md, "Method calls"): every method call of a build at once, one thread per
//! call, against sorted tables instead of hash maps and a solver.
//!
//! Per call: the receiver's autoderef chain (builtin derefs, and `Deref::Target` read from the build-wide goal table,
//! `probe_src`), the inherent candidates of every step (binary search of `(simplified type, name)`), the trait
//! candidates (binary search of the name, each trait kept if it is in scope: binary search of the call's sorted
//! traits), then the probe's order: per step, by value, `&`, `&mut`, the first inherent candidate whose receiver type
//! matches the adjusted step (`xform`: the one-way unification of `probe.rs`'s `xform_matches`) is the pick; else the
//! trait candidates that match there are goals for the solver (`Need`): today's `trait_applies`, which the GPU design
//! answers from the goal table in the next round. What today's probe does beyond that (visibility, unstable items,
//! the ambiguity waits, `param_cands`, arbitrary self types, `*const` and pinned receivers) is out of this measurement:
//! the comparison with today's pick counts where it matters.
//!
//! Three versions of the same decision: `Twin` (the kernel's shape: flat sorted tables, a bounded stack, fuel; the
//! Metal kernel `g2p_probe` mirrors it), `reference` (today's structures: the facts' hash maps, `Tcx::mk`,
//! `canonicalize`, `unify_args`) and the GPU (`probe_metal`).

use super::file::Sections;
use concorde_ty::consts::{CONST_TAG, UNSET, ck, tf, tk};
use concorde_ty::solve_cpu::Tcx;
use concorde_ty::solve_cpu::tcx::{FxMap, dyn_parts};
use concorde_ty::solve_cpu::unify::{UState, unify_args};

/// Flags of a call (`pb_flags`).
pub mod flag {
    /// The receiver has no type (an unsupported body).
    pub const BAD_RECV: u32 = 1;
    /// The receiver or a step holds an inference variable (an `InferLeft` body): the CPU's.
    pub const INFER: u32 = 2;
    /// A step is a type parameter or a projection (today's `param_cands` may apply).
    pub const PARAM_STEP: u32 = 4;
}

/// The decision of one call.
pub mod st {
    /// An inherent method matched (`item`, at `step`, `mode`).
    pub const INH: u32 = 1;
    /// No inherent method matched before trait candidates did at `step`, `mode`: they are goals for the solver.
    pub const NEED: u32 = 2;
    /// No candidate matched anywhere.
    pub const NONE: u32 = 3;
    /// Left to the CPU (flags, a `*mut` receiver past its autorefs, a stack, list or fuel limit, a variable).
    pub const CPU: u32 = 4;
}

/// Limits of a thread (the kernel's arrays).
pub const MAX_STEPS: usize = 12;
pub const MAX_INH: usize = 64;
pub const MAX_TC: usize = 64;
pub const MAX_GEN: usize = 32;
pub const MAX_STACK: usize = 48;
pub const MAX_HITS: usize = 4;
/// A matcher's fuel per candidate test.
pub const MATCH_FUEL: u32 = 512;
/// The adjusted receiver `&s` / `&mut s` of an autoref, which the interner may not hold: a virtual id.
pub const VIRT: u32 = 0x7FFF_FFFE;
/// Any real id is below this.
pub const BIG: u32 = 0x7000_0000;

/// A call's decision, as the kernel writes it (`OUT` words).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decision {
    pub status: u32,
    pub step: u32,
    pub mode: u32,
    pub item: u32,
    pub n_inh: u32,
    pub n_tc: u32,
    pub n_hits: u32,
    pub hits: Vec<(u32, u32)>,
    pub chain: Vec<u32>,
    /// Loop steps the call took (binary search halvings, candidates, matcher steps): the kernel's fuel.
    pub tests: u32,
}

/// The workload and tables (`probe.bin`).
pub struct ProbeData {
    pub ents: Vec<[u32; 4]>,
    pub pool: Vec<u32>,
    pub recv: Vec<u32>,
    pub name: Vec<u32>,
    pub env: Vec<u32>,
    pub pick: Vec<u32>,
    pub flags: Vec<u32>,
    pub scope_off: Vec<u32>,
    pub scope: Vec<u32>,
    pub chain_off: Vec<u32>,
    pub chain: Vec<u32>,
    pub dr_env: Vec<u32>,
    pub dr_ty: Vec<u32>,
    pub dr_val: Vec<u32>,
    pub sl_key: Vec<u32>,
    pub sl_val: Vec<u32>,
    pub ih_simp: Vec<u32>,
    pub ih_name: Vec<u32>,
    pub ih_off: Vec<u32>,
    pub ih_impl: Vec<u32>,
    pub ih_item: Vec<u32>,
    pub mb_name: Vec<u32>,
    pub mb_off: Vec<u32>,
    pub mb_trait: Vec<u32>,
    pub mb_item: Vec<u32>,
    pub def_input0: Vec<u32>,
    pub def_ngen: Vec<u32>,
    pub boxed: u32,
}

impl ProbeData {
    pub fn load(s: &Sections) -> Result<ProbeData, String> {
        let g = |n: &str| s.get(n).map(|v| v.to_vec());
        Ok(ProbeData {
            ents: super::dump::get_ents(s, "ents")?,
            pool: g("pool")?,
            recv: g("pb_recv")?,
            name: g("pb_name")?,
            env: g("pb_env")?,
            pick: g("pb_pick")?,
            flags: g("pb_flags")?,
            scope_off: g("pb_scope_off")?,
            scope: g("scope")?,
            chain_off: g("pb_chain_off")?,
            chain: g("chain")?,
            dr_env: g("dr_env")?,
            dr_ty: g("dr_ty")?,
            dr_val: g("dr_val")?,
            sl_key: g("sl_key")?,
            sl_val: g("sl_val")?,
            ih_simp: g("ih_simp")?,
            ih_name: g("ih_name")?,
            ih_off: g("ih_off")?,
            ih_impl: g("ih_impl")?,
            ih_item: g("ih_item")?,
            mb_name: g("mb_name")?,
            mb_off: g("mb_off")?,
            mb_trait: g("mb_trait")?,
            mb_item: g("mb_item")?,
            def_input0: g("def_input0")?,
            def_ngen: g("def_ngen")?,
            boxed: s.get("consts")?[0],
        })
    }

    pub fn n(&self) -> usize {
        self.recv.len()
    }

    fn list(&self, id: u32) -> &[u32] {
        let len = self.pool[id as usize - 1] as usize;
        &self.pool[id as usize..id as usize + len]
    }
}

/// The first index of `keys` at or after `k` (lexicographic pairs when `hi` is given); each halving is a step.
fn lower_bound(lo_keys: &[u32], hi_keys: Option<&[u32]>, k: (u32, u32), steps: &mut u32) -> usize {
    let (mut lo, mut hi) = (0usize, lo_keys.len());
    while lo < hi {
        *steps += 1;
        let mid = (lo + hi) / 2;
        let key = match hi_keys {
            Some(h) => (h[mid], lo_keys[mid]),
            None => (lo_keys[mid], 0),
        };
        if key < k { lo = mid + 1 } else { hi = mid }
    }
    lo
}

/// `simp_raw` (`solve_cpu::assemble`) with the virtual types.
fn simp(d: &ProbeData, t: u32, virt: [u32; 4]) -> u32 {
    let e = if t == VIRT { virt } else { d.ents[t as usize] };
    let len = |l: u32| d.pool[l as usize - 1];
    match e[0] {
        tk::BOOL => 1 << 24,
        tk::CHAR => 2 << 24,
        tk::STR => 3 << 24,
        tk::NEVER => 4 << 24,
        tk::INT => (5 << 24) | e[1],
        tk::UINT => (6 << 24) | e[1],
        tk::FLOAT => (7 << 24) | e[1],
        tk::TUPLE => (8 << 24) | len(e[1]),
        tk::ARRAY => 9 << 24,
        tk::SLICE => 10 << 24,
        tk::PTR_CONST => 11 << 24,
        tk::PTR_MUT => (11 << 24) | 1,
        tk::REF => 12 << 24,
        tk::REF_MUT => (12 << 24) | 1,
        tk::FN_PTR => (13 << 24) | (len(e[1]) - 2),
        tk::ADT => (14 << 24) | (e[1] & 0xFF_FFFF),
        tk::FOREIGN => (15 << 24) | (e[1] & 0xFF_FFFF),
        tk::DYN => (16 << 24) | (d.list(e[1])[0] & 0xFF_FFFF),
        tk::FN_DEF => (17 << 24) | (e[1] & 0xFF_FFFF),
        tk::CLOSURE => (18 << 24) | (e[1] & 0xFF_FFFF),
        _ => u32::MAX,
    }
}

/// The matcher's verdict.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum M {
    No,
    Yes,
    Cpu,
}

/// `xform_matches` in kernel shape: does `item`'s receiver type accept step `s` adjusted by `mode` (0 by value, 1 `&`,
/// 2 `&mut`)? `run_fuel`'s pattern mode, over flat tables, without inference variables (a variable is `Cpu`).
pub fn xform(d: &ProbeData, item: u32, mode: u32, s: u32, tests: &mut u32) -> M {
    let input0 = d.def_input0.get(item as usize).copied().unwrap_or(UNSET);
    if input0 == UNSET {
        return M::No;
    }
    let ng = d.def_ngen[item as usize] as usize;
    if ng > MAX_GEN {
        return M::Cpu;
    }
    let virt = [if mode == 1 { tk::REF } else { tk::REF_MUT }, s, 0, d.ents[s as usize][3]];
    let adj = if mode == 0 { s } else { VIRT };
    let ent = |t: u32| if t == VIRT { virt } else { d.ents[t as usize] };
    if matches!(ent(adj)[0], tk::ALIAS_PROJ | tk::ALIAS_OPAQUE) && ent(input0)[0] != tk::PARAM {
        return M::No;
    }
    let mut pbind = [UNSET; MAX_GEN];
    let mut stack = [(0u32, 0u32, false); MAX_STACK];
    stack[0] = (input0, adj, true);
    let mut sp = 1usize;
    let mut fuel = MATCH_FUEL;
    let first = |c: u32| -> u32 {
        let l = c & !CONST_TAG;
        if d.pool[l as usize - 1] == 0 { ck::ERROR } else { d.pool[l as usize] }
    };
    let has_param =
        |t: u32| -> bool { if t & CONST_TAG != 0 { first(t) == ck::PARAM } else { ent(t)[3] & tf::HAS_PARAM != 0 } };
    while sp > 0 {
        *tests += 1;
        if fuel == 0 {
            return M::Cpu;
        }
        fuel -= 1;
        sp -= 1;
        let (p, t, pat) = stack[sp];
        if p == t && !(pat && p != UNSET && p != 0 && has_param(p)) {
            continue;
        }
        if p == UNSET || t == UNSET || p == 0 || t == 0 {
            return M::No;
        }
        if (p ^ t) & CONST_TAG != 0 {
            let (c, o) = if p & CONST_TAG != 0 { (p, t) } else { (t, p) };
            let f = first(c);
            if f == ck::ERROR || f == ck::INFER || ent(o)[0] == tk::ERROR {
                continue;
            }
            return M::No;
        }
        if p & CONST_TAG != 0 {
            let (pf, tf_) = (first(p), first(t));
            if pat && pf == ck::PARAM {
                let idx = d.pool[(p & !CONST_TAG) as usize + 1] as usize;
                if idx >= ng {
                    return M::No;
                }
                if pbind[idx] == UNSET {
                    pbind[idx] = t;
                } else {
                    if sp == MAX_STACK {
                        return M::Cpu;
                    }
                    stack[sp] = (pbind[idx], t, false);
                    sp += 1;
                }
                continue;
            }
            if [pf, tf_].iter().any(|&k| k == ck::ERROR || k == ck::UNEVAL || k == ck::INFER) {
                continue;
            }
            return M::No;
        }
        let (pe, te) = (ent(p), ent(t));
        if pat && pe[0] == tk::PARAM {
            let idx = pe[1] as usize;
            if idx >= ng {
                return M::No;
            }
            if pbind[idx] == UNSET {
                pbind[idx] = t;
            } else {
                if sp == MAX_STACK {
                    return M::Cpu;
                }
                stack[sp] = (pbind[idx], t, false);
                sp += 1;
            }
            continue;
        }
        if pe[0] == tk::INFER || te[0] == tk::INFER {
            return M::Cpu;
        }
        if pe[0] == tk::ALIAS_PROJ || te[0] == tk::ALIAS_PROJ {
            continue;
        }
        if pe[0] != te[0] {
            return M::No;
        }
        match pe[0] {
            tk::PARAM => return M::No,
            tk::ERROR => continue,
            tk::FOREIGN | tk::INT | tk::UINT | tk::FLOAT | tk::BOOL | tk::CHAR | tk::STR | tk::NEVER => return M::No,
            tk::ADT | tk::FN_DEF | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_INHERENT | tk::ALIAS_FREE
                if pe[1] != te[1] =>
            {
                return M::No;
            }
            tk::FN_PTR if d.list(pe[1])[0] != d.list(te[1])[0] || pe[2] != te[2] => return M::No,
            tk::DYN => {
                if pe[2] != te[2] {
                    return M::No;
                }
                let (lp, lt) = (d.list(pe[1]), d.list(te[1]));
                let (dp, dt) = (dyn_parts(lp), dyn_parts(lt));
                if dp.principal != dt.principal || dp.args.len() != dt.args.len() || dp.binds.len() != dt.binds.len() {
                    return M::No;
                }
                if lp[dp.autos.clone()] != lt[dt.autos.clone()] {
                    // Auto traits compared as sets (`run_fuel`'s dedup): rare, the CPU's.
                    return M::Cpu;
                }
                if lp[dp.binds.clone()].chunks(2).zip(lt[dt.binds.clone()].chunks(2)).any(|(a, b)| a[0] != b[0]) {
                    return M::No;
                }
            }
            _ => {}
        }
        let (kp, kt) = (kids(d, pe), kids(d, te));
        if kp.len() != kt.len() {
            return M::No;
        }
        if sp + kp.len() > MAX_STACK {
            return M::Cpu;
        }
        for i in (0..kp.len()).rev() {
            *tests += 1;
            stack[sp] = (kp[i], kt[i], pat);
            sp += 1;
        }
    }
    M::Yes
}

/// `Tcx::kids` over the flat tables.
fn kids(d: &ProbeData, e: [u32; 4]) -> Vec<u32> {
    match e[0] {
        tk::TUPLE => d.list(e[1]).to_vec(),
        tk::ARRAY => vec![e[1], CONST_TAG | e[2]],
        tk::SLICE | tk::PTR_CONST | tk::PTR_MUT | tk::REF | tk::REF_MUT => vec![e[1]],
        tk::FN_DEF
        | tk::CLOSURE
        | tk::ADT
        | tk::ALIAS_PROJ
        | tk::ALIAS_OPAQUE
        | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE => {
            if e[2] != 0 && e[2] != UNSET {
                d.list(e[2]).to_vec()
            } else {
                vec![]
            }
        }
        tk::FN_PTR => d.list(e[1])[1..].to_vec(),
        tk::DYN => {
            let l = d.list(e[1]);
            let p = dyn_parts(l);
            let mut v = l[p.args].to_vec();
            v.extend(l[p.binds].chunks(2).map(|c| c[1]));
            v
        }
        _ => vec![],
    }
}

/// The autoderef chain of call `p` from the tables; `None` when a step holds a variable.
pub fn chain(d: &ProbeData, p: usize, steps: &mut u32) -> Option<Vec<u32>> {
    let env = d.env[p];
    let mut t = d.recv[p];
    let mut out = vec![t];
    for _ in 0..10 {
        *steps += 1;
        let e = d.ents[t as usize];
        let next = match e[0] {
            tk::REF | tk::REF_MUT => Some(e[1]),
            tk::ADT if e[1] == d.boxed => {
                if e[2] != 0 && d.pool[e[2] as usize - 1] > 0 {
                    Some(d.pool[e[2] as usize])
                } else {
                    None
                }
            }
            tk::ADT | tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => {
                let i = lower_bound(&d.dr_ty, Some(&d.dr_env), (env, t), steps);
                (i < d.dr_ty.len() && d.dr_env[i] == env && d.dr_ty[i] == t && d.dr_val[i] != UNSET)
                    .then(|| d.dr_val[i])
            }
            _ => None,
        };
        match next {
            Some(n) if d.ents[n as usize][3] & tf::HAS_INFER != 0 => return None,
            Some(n) => {
                out.push(n);
                t = n;
            }
            None => break,
        }
    }
    if d.ents[t as usize][0] == tk::ARRAY {
        let i = lower_bound(&d.sl_key, None, (t, 0), steps);
        if i < d.sl_key.len() && d.sl_key[i] == t {
            out.push(d.sl_val[i]);
        }
    }
    Some(out)
}

/// The twin's decision for call `p`.
pub fn decide(d: &ProbeData, p: usize) -> Decision {
    let mut dec = Decision::default();
    if d.flags[p] & (flag::BAD_RECV | flag::INFER) != 0 {
        dec.status = st::CPU;
        return dec;
    }
    let Some(steps) = chain(d, p, &mut dec.tests) else {
        dec.status = st::CPU;
        return dec;
    };
    let name = d.name[p];
    let scope = &d.scope[d.scope_off[p] as usize..d.scope_off[p + 1] as usize];
    // Inherent candidates of every step, in order, each once.
    let mut inh: Vec<(u32, u32)> = vec![];
    for &s in &steps {
        let k = (simp(d, s, [0; 4]), name);
        let i = lower_bound(&d.ih_name, Some(&d.ih_simp), k, &mut dec.tests);
        if i < d.ih_simp.len() && (d.ih_simp[i], d.ih_name[i]) == k {
            for j in d.ih_off[i] as usize..d.ih_off[i + 1] as usize {
                let c = (d.ih_impl[j], d.ih_item[j]);
                dec.tests += 1 + inh.len() as u32;
                if !inh.contains(&c) {
                    if inh.len() == MAX_INH {
                        dec.status = st::CPU;
                        return dec;
                    }
                    inh.push(c);
                }
            }
        }
    }
    // Trait candidates: methods of this name whose trait is in scope.
    let mut tc: Vec<(u32, u32)> = vec![];
    let i = lower_bound(&d.mb_name, None, (name, 0), &mut dec.tests);
    if i < d.mb_name.len() && d.mb_name[i] == name {
        for j in d.mb_off[i] as usize..d.mb_off[i + 1] as usize {
            dec.tests += 1;
            let x = lower_bound(scope, None, (d.mb_trait[j], 0), &mut dec.tests);
            if x < scope.len() && scope[x] == d.mb_trait[j] {
                if tc.len() == MAX_TC {
                    dec.status = st::CPU;
                    return dec;
                }
                tc.push((d.mb_trait[j], d.mb_item[j]));
            }
        }
    }
    dec.n_inh = inh.len() as u32;
    dec.n_tc = tc.len() as u32;
    dec.chain = steps.clone();
    for (si, &s) in steps.iter().enumerate() {
        for mode in 0..3u32 {
            for &(_, item) in &inh {
                match xform(d, item, mode, s, &mut dec.tests) {
                    M::Yes => {
                        (dec.status, dec.step, dec.mode, dec.item) = (st::INH, si as u32, mode, item);
                        return dec;
                    }
                    M::Cpu => {
                        dec.status = st::CPU;
                        return dec;
                    }
                    M::No => {}
                }
            }
            for &(tr, item) in &tc {
                match xform(d, item, mode, s, &mut dec.tests) {
                    M::Yes => {
                        if dec.hits.len() < MAX_HITS {
                            dec.hits.push((tr, item));
                        }
                        dec.n_hits += 1;
                    }
                    M::Cpu => {
                        dec.status = st::CPU;
                        dec.hits.clear();
                        dec.n_hits = 0;
                        return dec;
                    }
                    M::No => {}
                }
            }
            if dec.n_hits > 0 {
                (dec.status, dec.step, dec.mode) = (st::NEED, si as u32, mode);
                return dec;
            }
        }
        if d.ents[s as usize][0] == tk::PTR_MUT {
            dec.status = st::CPU;
            return dec;
        }
    }
    dec.status = st::NONE;
    dec
}

/// Today's structures for the same decision: the facts' hash maps, the deref answers in a hash map, `Tcx::mk` for the
/// adjusted receivers, `canonicalize` and `unify_args` (`probe.rs`'s `xform_matches`).
pub struct Maps {
    pub inh: FxMap<(u32, u32), Vec<(u32, u32)>>,
    pub mbn: FxMap<u32, Vec<(u32, u32)>>,
    pub deref: FxMap<(u32, u32), u32>,
    pub slice: FxMap<u32, u32>,
}

impl Maps {
    pub fn new(d: &ProbeData) -> Maps {
        let mut m =
            Maps { inh: FxMap::default(), mbn: FxMap::default(), deref: FxMap::default(), slice: FxMap::default() };
        for i in 0..d.ih_simp.len() {
            let r = d.ih_off[i] as usize..d.ih_off[i + 1] as usize;
            m.inh.insert((d.ih_simp[i], d.ih_name[i]), r.map(|j| (d.ih_impl[j], d.ih_item[j])).collect());
        }
        for i in 0..d.mb_name.len() {
            let r = d.mb_off[i] as usize..d.mb_off[i + 1] as usize;
            m.mbn.insert(d.mb_name[i], r.map(|j| (d.mb_trait[j], d.mb_item[j])).collect());
        }
        for i in 0..d.dr_ty.len() {
            m.deref.insert((d.dr_env[i], d.dr_ty[i]), d.dr_val[i]);
        }
        for i in 0..d.sl_key.len() {
            m.slice.insert(d.sl_key[i], d.sl_val[i]);
        }
        m
    }
}

fn xform_ref(d: &ProbeData, tcx: &mut Tcx, item: u32, adj: u32) -> bool {
    let input0 = d.def_input0.get(item as usize).copied().unwrap_or(UNSET);
    if input0 == UNSET {
        return false;
    }
    if matches!(tcx.kind(adj), tk::ALIAS_PROJ | tk::ALIAS_OPAQUE) && tcx.kind(input0) != tk::PARAM {
        return false;
    }
    let (canon, _vars) = tcx.canonicalize(&[adj]);
    let mut st = UState::new(d.def_ngen[item as usize] as usize);
    unify_args(tcx, &[input0], &canon, &mut st, false)
}

/// Call `p` decided with today's structures (`tcx`: a copy of the dump's interner the adjusted receivers go into).
pub fn reference(d: &ProbeData, m: &Maps, tcx: &mut Tcx, p: usize) -> Decision {
    let mut dec = Decision::default();
    if d.flags[p] & (flag::BAD_RECV | flag::INFER) != 0 {
        dec.status = st::CPU;
        return dec;
    }
    let env = d.env[p];
    let mut steps = vec![d.recv[p]];
    let mut t = d.recv[p];
    for _ in 0..10 {
        let e = tcx.ent(t);
        let next = match e[0] {
            tk::REF | tk::REF_MUT => Some(e[1]),
            tk::ADT if e[1] == d.boxed => tcx.list(e[2]).first().copied(),
            tk::ADT | tk::PARAM | tk::ALIAS_PROJ | tk::ALIAS_OPAQUE => {
                m.deref.get(&(env, t)).copied().filter(|&x| x != UNSET)
            }
            _ => None,
        };
        match next {
            Some(n) if tcx.flags(n) & tf::HAS_INFER != 0 => {
                dec.status = st::CPU;
                return dec;
            }
            Some(n) => {
                steps.push(n);
                t = n;
            }
            None => break,
        }
    }
    if let Some(&sl) = m.slice.get(&t) {
        steps.push(sl);
    }
    let name = d.name[p];
    let scope = &d.scope[d.scope_off[p] as usize..d.scope_off[p + 1] as usize];
    let mut inh: Vec<(u32, u32)> = vec![];
    for &s in &steps {
        let sp = concorde_ty::solve_cpu::simp_of(tcx, s);
        for &c in m.inh.get(&(sp, name)).into_iter().flatten() {
            if !inh.contains(&c) {
                inh.push(c);
            }
        }
    }
    let tc: Vec<(u32, u32)> = m
        .mbn
        .get(&name)
        .map(|v| v.iter().copied().filter(|(t, _)| scope.binary_search(t).is_ok()).collect())
        .unwrap_or_default();
    dec.n_inh = inh.len() as u32;
    dec.n_tc = tc.len() as u32;
    dec.chain = steps.clone();
    for (si, &s) in steps.iter().enumerate() {
        for mode in 0..3u32 {
            let adj = match mode {
                0 => s,
                1 => tcx.mk(tk::REF, s, 0),
                _ => tcx.mk(tk::REF_MUT, s, 0),
            };
            if let Some(&(_, item)) = inh.iter().find(|c| xform_ref(d, tcx, c.1, adj)) {
                (dec.status, dec.step, dec.mode, dec.item) = (st::INH, si as u32, mode, item);
                return dec;
            }
            for &(tr, item) in &tc {
                if xform_ref(d, tcx, item, adj) {
                    if dec.hits.len() < MAX_HITS {
                        dec.hits.push((tr, item));
                    }
                    dec.n_hits += 1;
                }
            }
            if dec.n_hits > 0 {
                (dec.status, dec.step, dec.mode) = (st::NEED, si as u32, mode);
                return dec;
            }
        }
        if tcx.kind(s) == tk::PTR_MUT {
            dec.status = st::CPU;
            return dec;
        }
    }
    dec.status = st::NONE;
    dec
}
