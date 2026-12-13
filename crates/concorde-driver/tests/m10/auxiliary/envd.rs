//@ edition: 2021
//@ rustc-env: CONCORDE_M10_LIB=from-the-library-build
// `env!` reads the environment of this crate's own build, not the program's.
pub fn lib_var() -> &'static str {
    env!("CONCORDE_M10_LIB")
}

pub fn program_var() -> Option<&'static str> {
    option_env!("CONCORDE_M10_PROGRAM")
}
