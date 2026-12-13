//@ edition: 2021
// Macros named like core's (`join`, `matches`), for `macreexp.rs` to re-export.
#[macro_export]
macro_rules! join {
    ($($e:expr),* $(,)?) => {
        ($($e * 10,)*)
    };
}
#[macro_export]
macro_rules! matches {
    ($e:expr) => {
        $e + 1000
    };
}
