//! Work beside the front's last stages: once every body is parsed and expanded the expander is only read until `run`
//! returns it, and after the splice, resolve, body paths and collect mostly wait for the GPU. A caller's job over the
//! final expander (`run_with`) runs on a thread of its own in that window.

use concorde_expand::driver::Expander;
use std::thread::JoinHandle;

/// A job reading the expander, joined by `join` or, on an early return, when dropped.
pub(crate) struct Side<R> {
    handle: Option<JoinHandle<R>>,
}

/// The expander, shared with the side job while the front only reads it.
struct ExRef(*const Expander);

// SAFETY: the pointer is dereferenced only by the side job, while `run` holds the expander and does not mutate it (from
// the end of the splice until `Side::join`, or the drop of `Side`, which both wait for the job), and the reads of
// both threads touch plain memory (columns, maps, the source), no thread-bound handles.
unsafe impl Send for ExRef {}

impl<R: Send> Side<R> {
    /// Starts `job` over `ex` on a thread of its own. The caller must not mutate or move `ex` before the returned
    /// `Side` is joined or dropped.
    pub(crate) fn start<'a>(ex: &'a Expander, job: impl FnOnce(&Expander) -> R + Send + 'a) -> Side<R>
    where
        R: 'a,
    {
        let at = ExRef(ex);
        let body = move || {
            let at = at;
            // SAFETY: see `ExRef`.
            job(unsafe { &*at.0 })
        };
        // SAFETY: the thread borrows `ex` and `job` for `'a`; `Side` joins it before they can go away (in `join`, or in
        // `drop` on every other path).
        let handle = unsafe { std::thread::Builder::new().name("front-side".into()).spawn_unchecked(body) }
            .expect("front side thread");
        Side { handle: Some(handle) }
    }

    pub(crate) fn join(mut self) -> Result<R, String> {
        let h = self.handle.take().expect("joined once");
        h.join().map_err(|_| "the front's side job panicked".to_string())
    }
}

impl<R> Drop for Side<R> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
