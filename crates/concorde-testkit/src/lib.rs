//! concorde-testkit: corpora, rustc oracle and differential runner for Concorde.
//!
//! CPU-only tooling (no GPU). Other crates' tests call [`run_differential`] with their compiler under test:
//!
//! ```ignore
//! let report = concorde_testkit::run_differential(
//!     |src, opts| my_compiler::compile_to_exe(src, &opts.rustc_args(), &opts.out_dir),
//!     &concorde_testkit::Filter { limit: Some(100), ..Default::default() },
//! );
//! assert!(report.pass_rate() > 90.0);
//! ```
//!
//! Setup, once per machine: `concorde-testkit fetch && concorde-testkit index`. Concorde itself is swept with
//! `concorde-testkit sweep` ([`concorde`]).

pub mod aux;
pub mod case;
pub mod concorde;
pub mod cond;
pub mod crates;
pub mod differential;
pub mod directives;
pub mod fetch;
pub mod hash;
pub mod index;
pub mod json;
pub mod native;
pub mod normalize;
pub mod options;
pub mod oracle;
pub mod paths;
pub mod proc;
pub mod report;
pub mod rustc;
pub mod sysroot;

pub use case::TestCase;
pub use differential::{Filter, run_differential, try_run_differential};
pub use options::Options;
pub use report::Report;
