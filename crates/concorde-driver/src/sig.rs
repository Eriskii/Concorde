//! The signature consts' check during the type check (`pipeline.rs`): the bodies go from the thread that prepares them
//! to the check's import thread, which checks them after its middle chunk's import (`exec::AfterImport`).

use concorde_cpu::trace;
use std::sync::Arc;

/// The signature consts handed from the thread that prepares them to the check's import thread, which checks them
/// after its middle chunk's import (`AfterImport`): the bodies once prepared (`None` inside: the preparation failed),
/// and the results.
#[derive(Default)]
pub struct SigBeside {
    bodies: std::sync::OnceLock<std::sync::Mutex<Option<Vec<concorde_check::ast::Body>>>>,
    done: std::sync::Mutex<Option<SigTyped>>,
}

/// Signature consts checked, by (fn, header node).
pub type SigTyped = Vec<((u32, u32), Arc<concorde_check::typed::TypedBody>)>;

impl SigBeside {
    /// On the import thread: waits for the bodies and checks them into `tcx` (`check_sig_consts_on`), their closures
    /// numbered from `next_closure` on.
    pub fn check(
        &self,
        f: &concorde_check::facts::Facts,
        w: &concorde_ty::solve_cpu::World,
        envs: Option<concorde_ty::solve_cpu::EnvTable<'_>>,
        tcx: &mut concorde_ty::solve_cpu::Tcx,
        next_closure: &mut u32,
    ) {
        let Some(bodies) = self.bodies.wait().lock().unwrap().take() else { return };
        let _span = trace::span("signature consts: check (during the check)");
        let done = concorde_check::session::check_sig_consts_on(f, w, envs, tcx, bodies, next_closure);
        *self.done.lock().unwrap() = Some(done);
    }

    /// After the check: the results, if the import thread checked the consts.
    pub fn take(&self) -> Option<SigTyped> {
        self.done.lock().unwrap().take()
    }

    /// The bodies the import thread did not take.
    pub fn left(&self) -> Option<Vec<concorde_check::ast::Body>> {
        self.bodies.get().and_then(|m| m.lock().unwrap().take())
    }
}

/// Hands the prepared bodies to `SigBeside` (`hand`), or nothing if dropped first, so the import thread never waits
/// for bodies that will not come.
pub struct SigGive<'a>(pub &'a SigBeside);

impl SigGive<'_> {
    pub fn hand(self, bodies: Vec<concorde_check::ast::Body>) -> Vec<concorde_check::ast::Body> {
        let _ = self.0.bodies.set(std::sync::Mutex::new(Some(bodies)));
        vec![]
    }
}

impl Drop for SigGive<'_> {
    fn drop(&mut self) {
        let _ = self.0.bodies.set(std::sync::Mutex::new(None));
    }
}
