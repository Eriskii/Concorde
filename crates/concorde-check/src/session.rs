//! Demand-driven checking: prepare and check arbitrary fn bodies by `DefId`, on one growing interner. The mono worklist
//! of the lowerer drives it (`ensure`), so only reachable bodies are ever parsed and typed.

use crate::cx::{Chk, Lang};
use crate::facts::Facts;
use crate::typed::TypedBody;
use concorde_ty::solve_cpu::tcx::FxMap;
use concorde_ty::solve_cpu::{Solver, Tcx, World};
use std::rc::Rc;

pub struct Session<'w> {
    pub f: &'w Facts,
    pub w: &'w World,
    pub lang: Lang,
    /// A stand-in interner swapped for the real one while a wave owns it.
    spare: Option<Tcx>,
    pub typed: FxMap<u32, Rc<TypedBody>>,
    /// Closure stand-in def -> (owner fn def, `E_CLOSURE` node).
    pub closures: FxMap<u32, (u32, u32)>,
    /// Defs whose body could not be prepared (no body, macro-made, extern).
    pub missing: FxMap<u32, ()>,
    pub waves: usize,
    pub ms: f64,
    pub prep_ms: f64,
}

impl<'w> Session<'w> {
    pub fn new(f: &'w Facts, w: &'w World) -> Session<'w> {
        let spare = Tcx::from_view(concorde_ty::interner::TyView { ents: &[[0; 4]], pool: &[0], n_types: 1 }, 1);
        Session {
            f,
            w,
            lang: Lang::new(f),
            spare: Some(spare),
            typed: FxMap::default(),
            closures: FxMap::default(),
            missing: FxMap::default(),
            waves: 0,
            ms: 0.0,
            prep_ms: 0.0,
        }
    }

    /// Checks one body as its own wave and returns the result without recording it under its def (an anonymous
    /// const of a signature, whose `def` is the fn it belongs to).
    pub fn check_detached(&mut self, tcx: &mut Tcx, body: crate::ast::Body) -> TypedBody {
        let t = std::mem::replace(tcx, self.spare.take().expect("spare interner"));
        let solver = Solver::new(self.w, t);
        let mut chk = Chk::new(self.f, self.w, solver, &self.lang, vec![&body]);
        chk.run();
        let mut out = chk.typed();
        let solver = chk.into_solver();
        self.spare = Some(std::mem::replace(tcx, solver.tcx));
        self.waves += 1;
        out.pop().unwrap_or_default()
    }

    /// Checks `bodies` (prepared) as one wave over `tcx` (the interner all type ids live in) and records the results.
    pub fn check(&mut self, tcx: &mut Tcx, bodies: Vec<crate::ast::Body>) {
        if bodies.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        let t = std::mem::replace(tcx, self.spare.take().expect("spare interner"));
        let refs: Vec<&crate::ast::Body> = bodies.iter().collect();
        let solver = Solver::new(self.w, t);
        let mut chk = Chk::new(self.f, self.w, solver, &self.lang, refs);
        chk.run();
        let out = chk.typed();
        let solver = chk.into_solver();
        self.spare = Some(std::mem::replace(tcx, solver.tcx));
        for tb in out {
            for c in &tb.closures {
                self.closures.insert(c.def, (tb.def, c.node));
            }
            self.typed.insert(tb.def, Rc::new(tb));
        }
        self.waves += 1;
        self.ms += t0.elapsed().as_secs_f64() * 1e3;
    }
}

/// What preparing more bodies needs (the expander mutably, the rest of the world read-only).
pub struct Provider<'a> {
    pub ex: &'a mut concorde_expand::driver::Expander,
    pub refs: crate::prep::WorldRefs<'a>,
    pub dump: &'a concorde_ty::dump::Dump<'a>,
    pub src: crate::prep::BodySrc,
}

impl Session<'_> {
    /// Prepares and checks the bodies of the fns in `defs` that are not checked yet, as one wave. Defs without a body
    /// (extern, macro-made) are remembered in `missing`.
    pub fn ensure(&mut self, tcx: &mut Tcx, prov: &mut Provider<'_>, defs: &[u32]) -> Result<(), String> {
        let mut need: Vec<u32> = defs.iter().copied().filter(|d| !self.typed.contains_key(d) && !self.missing.contains_key(d)).collect();
        need.sort_unstable();
        need.dedup();
        if need.is_empty() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let bodies = crate::prep::prepare_defs(prov.ex, &prov.refs, prov.dump, &mut prov.src, self.f, self.w, &need)?;
        self.prep_ms += t0.elapsed().as_secs_f64() * 1e3;
        for d in &need {
            if !bodies.iter().any(|b| b.def == *d) {
                self.missing.insert(*d, ());
            }
        }
        self.check(tcx, bodies);
        Ok(())
    }
}
